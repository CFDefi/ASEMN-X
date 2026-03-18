"""Metrics logging — TensorBoard, JSON lines, and console output.

Tracks loss curves, learning rate, expert utilization, ACT halt depths,
and memory health metrics throughout training.
"""

from __future__ import annotations

import json
import time
import logging
import os
from collections import defaultdict
from typing import Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class MetricsLogger:
    """Unified training metrics logger.

    Outputs to:
      - TensorBoard (if tensorboard is installed)
      - JSON lines file (always)
      - Python logger / stdout (periodic)

    Args:
        log_dir: directory for log files
        console_every: print to console every N steps
        use_tensorboard: attempt to use TensorBoard
    """

    def __init__(
        self,
        log_dir: str = "logs",
        console_every: int = 100,
        use_tensorboard: bool = True,
    ):
        os.makedirs(log_dir, exist_ok=True)
        self.log_dir = log_dir
        self.console_every = console_every

        # JSON lines log
        self._jsonl_path = os.path.join(log_dir, "metrics.jsonl")
        self._jsonl_file = open(self._jsonl_path, "a", encoding="utf-8")

        # TensorBoard
        self._tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self._tb_writer = SummaryWriter(log_dir=os.path.join(log_dir, "tb"))
                logger.info("TensorBoard logging enabled")
            except ImportError:
                logger.info("TensorBoard not available, using JSON-only logging")

        # Running averages
        self._running: dict[str, list[float]] = defaultdict(list)
        self._start_time = time.time()

    def log_step(self, step: int, metrics: dict[str, float]) -> None:
        """Log metrics for a single training step.

        Args:
            step: global training step
            metrics: dict of metric_name → scalar value
        """
        # Add timestamp
        record = {"step": step, "time": time.time() - self._start_time}
        record.update(metrics)

        # JSON lines
        self._jsonl_file.write(json.dumps(record) + "\n")
        self._jsonl_file.flush()

        # TensorBoard
        if self._tb_writer is not None:
            for k, v in metrics.items():
                self._tb_writer.add_scalar(k, v, global_step=step)

        # Running averages
        for k, v in metrics.items():
            self._running[k].append(v)

        # Console
        if step % self.console_every == 0 and step > 0:
            self._print_console(step)

    def log_histogram(self, step: int, name: str, values) -> None:
        """Log a histogram (e.g. halt depth distribution).

        Args:
            step: global step
            name: metric name
            values: tensor or list of values
        """
        if self._tb_writer is not None:
            import torch
            if not isinstance(values, torch.Tensor):
                values = torch.tensor(values, dtype=torch.float32)
            self._tb_writer.add_histogram(name, values, global_step=step)

    def log_expert_utilization(self, step: int, utilization: dict[str, float]) -> None:
        """Log per-domain expert utilization.

        Args:
            step: global step
            utilization: domain_name → fraction of tokens routed
        """
        for domain, frac in utilization.items():
            self.log_step(step, {f"expert_util/{domain}": frac})

    def _print_console(self, step: int) -> None:
        """Print running averages to console."""
        window = self.console_every
        parts = [f"step={step}"]
        for k, v in sorted(self._running.items()):
            recent = v[-window:]
            avg = sum(recent) / len(recent)
            parts.append(f"{k}={avg:.4f}")
        elapsed = time.time() - self._start_time
        parts.append(f"elapsed={elapsed:.0f}s")
        logger.info(" | ".join(parts))

    def get_running_average(self, key: str, window: int = 100) -> Optional[float]:
        """Get running average for a metric."""
        vals = self._running.get(key, [])
        if not vals:
            return None
        recent = vals[-window:]
        return sum(recent) / len(recent)

    def close(self) -> None:
        """Flush and close all outputs."""
        self._jsonl_file.close()
        if self._tb_writer is not None:
            self._tb_writer.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
