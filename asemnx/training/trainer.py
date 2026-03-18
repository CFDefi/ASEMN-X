"""Training loop for ASEMN-X.

Full-featured trainer with:
  - Gradient accumulation and clipping
  - Mixed precision (AMP)
  - Checkpointing (auto-save, resume)
  - Metrics logging (TensorBoard, JSON, console)
  - Expert utilization tracking
  - ACT halt depth histograms
  - Memory health monitoring
  - Warmup + cosine LR schedule
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from typing import Iterator, Optional
import logging

from ..config import ASEMNXConfig
from ..model import ASEMNXModel
from .checkpointing import CheckpointManager, load_checkpoint
from .logging_utils import MetricsLogger

logger = logging.getLogger(__name__)


class ASEMNXTrainer:
    """Full-featured training loop for ASEMN-X.

    Args:
        model: ASEMNXModel instance
        config: ASEMNXConfig with training hyperparameters
        device: training device ("cpu", "cuda", "cuda:0", etc.)
        log_dir: directory for logs and checkpoints
        resume_from: path to checkpoint to resume from
    """

    def __init__(
        self,
        model: ASEMNXModel,
        config: ASEMNXConfig,
        device: torch.device | str = "cpu",
        log_dir: str = "runs",
        resume_from: Optional[str] = None,
    ):
        self.model = model.to(device)
        self.config = config
        self.device = device
        tc = config.training

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=tc.learning_rate,
            weight_decay=tc.weight_decay,
        )

        self.scaler = GradScaler(enabled=tc.mixed_precision)
        self.grad_accum_steps = tc.grad_accum_steps
        self.mixed_precision = tc.mixed_precision
        self.max_steps = tc.max_steps
        self.warmup_steps = tc.warmup_steps
        self.max_grad_norm = 1.0  # gradient clipping threshold

        # Logging
        self.metrics_logger = MetricsLogger(
            log_dir=log_dir,
            console_every=100,
            use_tensorboard=True,
        )

        # Checkpointing
        self.ckpt_manager = CheckpointManager(
            save_dir=f"{log_dir}/checkpoints",
            save_every=1000,
            keep_last=3,
        )

        # Resume
        self.global_step = 0
        if resume_from is not None:
            self.global_step = load_checkpoint(
                resume_from, self.model, self.optimizer, str(device)
            )
            logger.info(f"Resumed from step {self.global_step}")

    def _get_lr(self) -> float:
        """Linear warmup then cosine decay."""
        if self.global_step < self.warmup_steps:
            return self.config.training.learning_rate * (
                self.global_step / max(1, self.warmup_steps)
            )
        progress = (self.global_step - self.warmup_steps) / max(
            1, self.max_steps - self.warmup_steps
        )
        return self.config.training.learning_rate * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    def _update_lr(self) -> None:
        lr = self._get_lr()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def _extract_metrics(self, output) -> dict[str, float]:
        """Extract all metrics from model output."""
        metrics = {}
        if output.loss is not None:
            metrics["loss"] = output.loss.item()
        if output.auxiliary_losses:
            for k, v in output.auxiliary_losses.items():
                if isinstance(v, torch.Tensor) and v.dim() == 0:
                    metrics[f"loss_{k}"] = v.item()
        if output.reasoning_steps is not None:
            metrics["reasoning_steps_avg"] = output.reasoning_steps.float().mean().item()
        if output.domain_probs is not None:
            probs = output.domain_probs
            entropy = -(probs * (probs + 1e-8).log()).sum(-1).mean().item()
            metrics["routing_entropy"] = entropy
        if output.confidence is not None:
            if isinstance(output.confidence, torch.Tensor):
                metrics["confidence"] = output.confidence.mean().item()
            else:
                metrics["confidence"] = float(output.confidence)
        return metrics

    def train_step(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> dict[str, float]:
        """Single training step (may be part of gradient accumulation).

        Args:
            input_ids: (batch, seq_len)
            labels: (batch, seq_len)

        Returns:
            Dict of loss components (scalars)
        """
        self.model.train()
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)

        with autocast(device_type=str(self.device).split(":")[0], enabled=self.mixed_precision):
            output = self.model(input_ids, labels)
            loss = output.loss / self.grad_accum_steps

        self.scaler.scale(loss).backward()

        return self._extract_metrics(output)

    def _optimizer_step(self) -> dict[str, float]:
        """Perform optimizer step with gradient clipping."""
        # Unscale for clipping
        self.scaler.unscale_(self.optimizer)

        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.max_grad_norm
        ).item()

        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()

        self.global_step += 1
        self._update_lr()

        return {"grad_norm": grad_norm, "lr": self._get_lr()}

    def train_epoch(
        self,
        data_iterator: Iterator,
        steps_per_epoch: Optional[int] = None,
    ) -> dict[str, float]:
        """Train for one epoch or specified number of steps.

        Args:
            data_iterator: yields dicts with "input_ids" and "labels", or
                           yields (input_ids, labels) tuples
            steps_per_epoch: if set, stop after this many optimizer steps

        Returns:
            Averaged metrics over the epoch
        """
        epoch_metrics: dict[str, list[float]] = {}
        accum_count = 0
        epoch_start = time.time()

        for batch in data_iterator:
            # Support both dict and tuple formats
            if isinstance(batch, dict):
                input_ids = batch["input_ids"]
                labels = batch["labels"]
            else:
                input_ids, labels = batch

            step_metrics = self.train_step(input_ids, labels)
            accum_count += 1

            for k, v in step_metrics.items():
                epoch_metrics.setdefault(k, []).append(v)

            if accum_count % self.grad_accum_steps == 0:
                optim_metrics = self._optimizer_step()
                step_metrics.update(optim_metrics)

                # Log all metrics
                self.metrics_logger.log_step(self.global_step, step_metrics)

                # Log halt depth histogram periodically
                if self.global_step % 500 == 0 and "reasoning_steps_avg" in step_metrics:
                    self.metrics_logger.log_histogram(
                        self.global_step, "halt_depth",
                        [step_metrics["reasoning_steps_avg"]],
                    )

                # Checkpoint
                self.ckpt_manager.save_if_due(
                    self.model, self.optimizer, self.global_step
                )

                # Check stopping conditions
                if steps_per_epoch and self.global_step >= steps_per_epoch:
                    break
                if self.global_step >= self.max_steps:
                    break

        elapsed = time.time() - epoch_start
        avg_metrics = {k: sum(v) / len(v) for k, v in epoch_metrics.items()}
        avg_metrics["epoch_time_sec"] = elapsed
        return avg_metrics

    def save(self, path: Optional[str] = None) -> str:
        """Force-save a checkpoint now."""
        from .checkpointing import save_checkpoint
        save_dir = path or f"{self.ckpt_manager.save_dir}"
        return save_checkpoint(
            self.model, self.optimizer, self.global_step, save_dir
        )
