"""Ablation runner — config-driven feature toggling for controlled experiments.

Trains N model variants and compares them on benchmarks to isolate
the contribution of each architectural feature.
"""

from __future__ import annotations

import copy
import json
import os
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

import torch

from ..config import ASEMNXConfig
from ..model import ASEMNXModel
from ..training.trainer import ASEMNXTrainer
from .benchmarks import ASEMNXEvaluator, BenchmarkResult

logger = logging.getLogger(__name__)


@dataclass
class AblationConfig:
    """Definition of one ablation experiment."""
    name: str
    description: str
    config_overrides: dict  # nested dict of config modifications


@dataclass
class AblationResult:
    """Result of one ablation experiment."""
    name: str
    description: str
    train_loss: float
    eval_results: dict[str, BenchmarkResult]
    total_params: int
    train_time_sec: float

    def summary(self) -> str:
        lines = [f"=== {self.name} ==="]
        lines.append(f"  {self.description}")
        lines.append(f"  params: {self.total_params:,}")
        lines.append(f"  train_loss: {self.train_loss:.4f}")
        lines.append(f"  train_time: {self.train_time_sec:.1f}s")
        for bench, result in self.eval_results.items():
            lines.append(f"  {bench}: {result.accuracy:.1%}")
        return "\n".join(lines)


# Pre-defined ablation experiments
STANDARD_ABLATIONS: list[AblationConfig] = [
    AblationConfig(
        name="full_model",
        description="Complete ASEMN-X (baseline)",
        config_overrides={},
    ),
    AblationConfig(
        name="transformer_only",
        description="Replace SSM blocks with additional attention blocks",
        config_overrides={"ssm": {"expand_factor": 0}},  # disables SSM path
    ),
    AblationConfig(
        name="flat_moe",
        description="Single-tier top-k routing (no domain hierarchy)",
        config_overrides={"experts": {"num_domain_families": 1}},
    ),
    AblationConfig(
        name="fixed_depth_1",
        description="Fixed reasoning depth = 1 (no adaptive computation)",
        config_overrides={
            "reasoning": {"max_recurrent_steps": 1},
            "governor": {"min_reasoning_steps": 1, "max_reasoning_steps": 1},
        },
    ),
    AblationConfig(
        name="fixed_depth_4",
        description="Fixed reasoning depth = 4",
        config_overrides={
            "reasoning": {"max_recurrent_steps": 4},
            "governor": {"min_reasoning_steps": 4, "max_reasoning_steps": 4},
        },
    ),
    AblationConfig(
        name="no_memory",
        description="Disable episodic and neural LTM",
        config_overrides={
            "memory": {
                "episodic_capacity": 0,
                "neural_ltm_size": 0,
            },
        },
    ),
    AblationConfig(
        name="no_verifier",
        description="Disable verifier loop and world model",
        config_overrides={
            "governor": {"enable_verifier_threshold": 999.0},  # never triggers
            "verifier": {"enable_world_model": False},
        },
    ),
    AblationConfig(
        name="static_compute",
        description="Always allocate full compute budget (no governor)",
        config_overrides={
            "governor": {"difficulty_thresholds": [0.0, 0.0]},  # always hard
        },
    ),
]


class AblationRunner:
    """Runs ablation experiments and produces comparison tables.

    Args:
        base_config: base ASEMNXConfig to modify
        ablations: list of AblationConfig, or None for standard ablations
        train_steps: number of training steps per ablation
        eval_benchmarks: benchmarks to evaluate on
        eval_samples: max samples per benchmark
        device: training/eval device
        output_dir: directory for results
    """

    def __init__(
        self,
        base_config: ASEMNXConfig,
        ablations: Optional[list[AblationConfig]] = None,
        train_steps: int = 1000,
        eval_benchmarks: Optional[list[str]] = None,
        eval_samples: int = 100,
        device: str = "cpu",
        output_dir: str = "ablation_results",
    ):
        self.base_config = base_config
        self.ablations = ablations or STANDARD_ABLATIONS
        self.train_steps = train_steps
        self.eval_benchmarks = eval_benchmarks or ["gsm8k", "arc"]
        self.eval_samples = eval_samples
        self.device = device
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def _apply_overrides(self, config: ASEMNXConfig, overrides: dict) -> ASEMNXConfig:
        """Apply nested config overrides."""
        cfg = copy.deepcopy(config)
        for section, values in overrides.items():
            if hasattr(cfg, section):
                section_obj = getattr(cfg, section)
                for key, val in values.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, val)
        return cfg

    def run_single(self, ablation: AblationConfig) -> AblationResult:
        """Run a single ablation experiment.

        Args:
            ablation: experiment configuration

        Returns:
            AblationResult with training and eval metrics
        """
        logger.info(f"Running ablation: {ablation.name}")

        # Build config variant
        cfg = self._apply_overrides(self.base_config, ablation.config_overrides)

        # Build model
        model = ASEMNXModel(cfg)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"  params: {total_params:,}")

        # Train
        trainer = ASEMNXTrainer(
            model, cfg, device=self.device,
            log_dir=os.path.join(self.output_dir, ablation.name),
        )

        # Synthetic data for now
        import random

        def data_gen():
            while True:
                ids = torch.randint(0, cfg.vocab_size, (cfg.training.batch_size, 128))
                yield {"input_ids": ids, "labels": ids.clone()}

        t0 = time.time()
        train_metrics = trainer.train_epoch(
            data_gen(), steps_per_epoch=self.train_steps
        )
        train_time = time.time() - t0

        # Evaluate
        evaluator = ASEMNXEvaluator(model, device=self.device)
        eval_results = evaluator.run_all(
            benchmarks=self.eval_benchmarks,
            max_samples=self.eval_samples,
        )

        result = AblationResult(
            name=ablation.name,
            description=ablation.description,
            train_loss=train_metrics.get("loss", float("inf")),
            eval_results=eval_results,
            total_params=total_params,
            train_time_sec=train_time,
        )

        logger.info(result.summary())
        return result

    def run_all(self) -> list[AblationResult]:
        """Run all ablation experiments and produce comparison table."""
        results = []
        for ablation in self.ablations:
            try:
                result = self.run_single(ablation)
                results.append(result)
            except Exception as e:
                logger.error(f"Ablation {ablation.name} failed: {e}")

        # Save comparison table
        self._save_comparison(results)
        return results

    def _save_comparison(self, results: list[AblationResult]) -> None:
        """Save markdown comparison table."""
        path = os.path.join(self.output_dir, "comparison.md")
        with open(path, "w") as f:
            f.write("# Ablation Results\n\n")

            # Header
            benches = self.eval_benchmarks
            header = "| Variant | Params | Train Loss | " + " | ".join(benches) + " | Time |\n"
            sep = "|---|---|---|" + "|".join(["---"] * len(benches)) + "|---|\n"
            f.write(header)
            f.write(sep)

            for r in results:
                bench_scores = []
                for b in benches:
                    if b in r.eval_results:
                        bench_scores.append(f"{r.eval_results[b].accuracy:.1%}")
                    else:
                        bench_scores.append("N/A")
                row = (
                    f"| {r.name} | {r.total_params:,} | {r.train_loss:.4f} | "
                    + " | ".join(bench_scores)
                    + f" | {r.train_time_sec:.0f}s |\n"
                )
                f.write(row)

            f.write(f"\n*{len(results)} experiments completed*\n")

        logger.info(f"Comparison table saved to {path}")
