"""Model profiler — FLOPs, memory, throughput, and scaling analysis.

Measures:
  - Parameter count per component
  - GPU memory breakdown (params, activations, gradients)
  - Forward and backward throughput at various batch/seq configurations
  - Tokens/sec scaling curves
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class ProfileResult:
    """Profiling results for a model configuration."""
    total_params: int
    param_breakdown: dict[str, int]
    param_memory_mb: float
    # Per-configuration throughput
    throughput_results: list[dict] = field(default_factory=list)
    # GPU memory breakdown (if available)
    gpu_memory_mb: Optional[float] = None
    peak_memory_mb: Optional[float] = None

    def summary(self) -> str:
        lines = ["=== Model Profile ==="]
        lines.append(f"Total parameters: {self.total_params:,}")
        lines.append(f"Parameter memory: {self.param_memory_mb:.1f} MB")
        lines.append("")
        lines.append("Parameter breakdown:")
        for comp, count in sorted(self.param_breakdown.items(), key=lambda x: -x[1]):
            pct = 100.0 * count / self.total_params
            lines.append(f"  {comp:<20s} {count:>12,} ({pct:.1f}%)")
        lines.append("")
        if self.throughput_results:
            lines.append("Throughput:")
            lines.append(f"  {'Batch':>6} {'Seq':>6} {'Fwd ms':>8} {'Bwd ms':>8} {'Tok/s':>10}")
            for t in self.throughput_results:
                lines.append(
                    f"  {t['batch']:>6} {t['seq']:>6} "
                    f"{t['fwd_ms']:>8.1f} {t['bwd_ms']:>8.1f} "
                    f"{t['tokens_per_sec']:>10.0f}"
                )
        if self.gpu_memory_mb is not None:
            lines.append(f"\nGPU memory allocated: {self.gpu_memory_mb:.1f} MB")
            lines.append(f"GPU peak memory: {self.peak_memory_mb:.1f} MB")
        return "\n".join(lines)


class ModelProfiler:
    """Profile ASEMN-X model performance.

    Args:
        model: ASEMNXModel instance
        device: profiling device
        warmup_steps: warmup iterations before timing
        measure_steps: iterations to average timing over
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        warmup_steps: int = 3,
        measure_steps: int = 10,
    ):
        self.model = model.to(device)
        self.device = device
        self.warmup_steps = warmup_steps
        self.measure_steps = measure_steps

    def count_parameters(self) -> dict[str, int]:
        """Count parameters per top-level component."""
        if hasattr(self.model, "count_parameters"):
            return self.model.count_parameters()

        counts: dict[str, int] = {}
        for name, p in self.model.named_parameters():
            comp = name.split(".")[0]
            counts[comp] = counts.get(comp, 0) + p.numel()
        counts["total"] = sum(p.numel() for p in self.model.parameters())
        return counts

    def measure_throughput(
        self,
        batch_sizes: list[int] = [1, 2, 4, 8],
        seq_lengths: list[int] = [64, 128, 256, 512],
        vocab_size: int = 32000,
    ) -> list[dict]:
        """Measure forward/backward throughput at various configurations.

        Args:
            batch_sizes: batch sizes to test
            seq_lengths: sequence lengths to test
            vocab_size: vocabulary size for generating test data

        Returns:
            List of throughput measurement dicts
        """
        results = []

        for bs in batch_sizes:
            for sl in seq_lengths:
                try:
                    result = self._measure_one(bs, sl, vocab_size)
                    results.append(result)
                    logger.info(
                        f"  batch={bs}, seq={sl}: "
                        f"fwd={result['fwd_ms']:.1f}ms, "
                        f"bwd={result['bwd_ms']:.1f}ms, "
                        f"{result['tokens_per_sec']:.0f} tok/s"
                    )
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        logger.warning(f"  batch={bs}, seq={sl}: OOM")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        raise

        return results

    def _measure_one(self, batch_size: int, seq_len: int, vocab_size: int) -> dict:
        """Measure throughput for one configuration."""
        self.model.train()
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=self.device)
        labels = torch.randint(0, vocab_size, (batch_size, seq_len), device=self.device)

        # Warmup
        for _ in range(self.warmup_steps):
            out = self.model(input_ids, labels)
            out.loss.backward()
            self.model.zero_grad()

        # Measure forward
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        fwd_times = []
        for _ in range(self.measure_steps):
            t0 = time.perf_counter()
            out = self.model(input_ids, labels)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            fwd_times.append(t1 - t0)

            # Also measure backward
            out.loss.backward()
            self.model.zero_grad()

        # Measure backward separately
        bwd_times = []
        for _ in range(self.measure_steps):
            out = self.model(input_ids, labels)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out.loss.backward()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            bwd_times.append(t1 - t0)
            self.model.zero_grad()

        avg_fwd = sum(fwd_times) / len(fwd_times)
        avg_bwd = sum(bwd_times) / len(bwd_times)
        total_tokens = batch_size * seq_len
        tokens_per_sec = total_tokens / (avg_fwd + avg_bwd)

        return {
            "batch": batch_size,
            "seq": seq_len,
            "fwd_ms": avg_fwd * 1000,
            "bwd_ms": avg_bwd * 1000,
            "total_ms": (avg_fwd + avg_bwd) * 1000,
            "tokens_per_sec": tokens_per_sec,
        }

    def measure_gpu_memory(
        self,
        batch_size: int = 4,
        seq_len: int = 256,
        vocab_size: int = 32000,
    ) -> dict[str, float]:
        """Measure GPU memory usage (CUDA only).

        Returns:
            Dict with allocated_mb, peak_mb, params_mb
        """
        if not torch.cuda.is_available():
            logger.warning("GPU memory profiling requires CUDA")
            return {}

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()

        # Baseline
        base = torch.cuda.memory_allocated() / 1e6

        # Forward + backward
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")
        labels = torch.randint(0, vocab_size, (batch_size, seq_len), device="cuda")

        out = self.model(input_ids, labels)
        fwd_mem = torch.cuda.memory_allocated() / 1e6

        out.loss.backward()
        bwd_mem = torch.cuda.memory_allocated() / 1e6
        peak = torch.cuda.max_memory_allocated() / 1e6

        self.model.zero_grad()
        torch.cuda.empty_cache()

        param_mem = sum(p.numel() * p.element_size() for p in self.model.parameters()) / 1e6

        return {
            "params_mb": param_mem,
            "fwd_allocated_mb": fwd_mem - base,
            "bwd_allocated_mb": bwd_mem - base,
            "peak_mb": peak,
        }

    def full_profile(
        self,
        batch_sizes: list[int] = [1, 2, 4],
        seq_lengths: list[int] = [64, 128, 256],
        vocab_size: int = 32000,
    ) -> ProfileResult:
        """Run full profiling suite.

        Returns:
            ProfileResult with all measurements
        """
        logger.info("Starting full model profile...")

        # Parameters
        param_counts = self.count_parameters()
        total = param_counts.pop("total", sum(param_counts.values()))
        param_mem = sum(
            p.numel() * p.element_size() for p in self.model.parameters()
        ) / 1e6

        # Throughput
        throughput = self.measure_throughput(batch_sizes, seq_lengths, vocab_size)

        # GPU memory
        gpu_mem = None
        peak_mem = None
        if torch.cuda.is_available():
            mem = self.measure_gpu_memory(batch_sizes[0], seq_lengths[0], vocab_size)
            gpu_mem = mem.get("fwd_allocated_mb")
            peak_mem = mem.get("peak_mb")

        result = ProfileResult(
            total_params=total,
            param_breakdown=param_counts,
            param_memory_mb=param_mem,
            throughput_results=throughput,
            gpu_memory_mb=gpu_mem,
            peak_memory_mb=peak_mem,
        )

        logger.info(result.summary())
        return result
