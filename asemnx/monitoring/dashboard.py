"""Runtime monitoring dashboard — tracks live inference metrics.

Monitors:
  - Expert utilization heatmap per domain family
  - ACT halt depth distribution
  - Memory bank occupancy (episodic fill, LTM weight drift)
  - Latency percentiles by difficulty tier
  - Confidence calibration curve
  - Token throughput over time
"""

from __future__ import annotations

import time
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class MonitorSnapshot:
    """Point-in-time monitoring snapshot."""
    timestamp: float
    total_requests: int
    total_tokens: int

    # Expert utilization (domain → fraction)
    expert_utilization: dict[str, float] = field(default_factory=dict)

    # Halt depth distribution (step_count → frequency)
    halt_depth_histogram: dict[int, int] = field(default_factory=dict)

    # Latency percentiles (ms)
    latency_p50: float = 0.0
    latency_p95: float = 0.0
    latency_p99: float = 0.0

    # Memory
    episodic_fill_pct: float = 0.0
    ltm_weight_norm: float = 0.0
    ltm_weight_drift: float = 0.0  # change since last snapshot

    # Throughput
    tokens_per_sec: float = 0.0

    # Confidence calibration
    avg_confidence: float = 0.0
    confidence_vs_accuracy: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"=== Monitor Snapshot (t={self.timestamp:.0f}s) ==="]
        lines.append(f"Requests: {self.total_requests}, Tokens: {self.total_tokens}")
        lines.append(f"Throughput: {self.tokens_per_sec:.0f} tok/s")
        lines.append(f"Latency: p50={self.latency_p50:.1f}ms, p95={self.latency_p95:.1f}ms, p99={self.latency_p99:.1f}ms")
        if self.expert_utilization:
            lines.append("Expert utilization: " + ", ".join(f"{k}={v:.1%}" for k, v in self.expert_utilization.items()))
        if self.halt_depth_histogram:
            lines.append(f"Halt depths: {dict(sorted(self.halt_depth_histogram.items()))}")
        lines.append(f"Episodic fill: {self.episodic_fill_pct:.1%}, LTM norm: {self.ltm_weight_norm:.2f}")
        return "\n".join(lines)


class RuntimeMonitor:
    """Live inference monitoring.

    Args:
        model: ASEMNXModel for inspecting internal state
        window_size: number of recent requests to track for percentiles
    """

    def __init__(self, model=None, window_size: int = 1000):
        self.model = model
        self.window_size = window_size
        self._start_time = time.time()

        # Accumulators
        self._request_count = 0
        self._token_count = 0
        self._latencies: list[float] = []
        self._halt_depths: list[int] = []
        self._domain_probs: list[torch.Tensor] = []
        self._confidences: list[float] = []
        self._last_ltm_norm: Optional[float] = None

    def record_request(
        self,
        latency_ms: float,
        tokens_generated: int,
        reasoning_steps: Optional[int] = None,
        domain_probs: Optional[torch.Tensor] = None,
        confidence: Optional[float] = None,
    ) -> None:
        """Record metrics from one inference request.

        Args:
            latency_ms: total request latency in milliseconds
            tokens_generated: number of tokens produced
            reasoning_steps: ACT steps taken (if available)
            domain_probs: domain probability distribution (if available)
            confidence: model confidence score (if available)
        """
        self._request_count += 1
        self._token_count += tokens_generated
        self._latencies.append(latency_ms)

        if reasoning_steps is not None:
            self._halt_depths.append(reasoning_steps)
        if domain_probs is not None:
            self._domain_probs.append(domain_probs.detach().cpu())
        if confidence is not None:
            self._confidences.append(confidence)

        # Trim to window
        if len(self._latencies) > self.window_size:
            self._latencies = self._latencies[-self.window_size:]
            self._halt_depths = self._halt_depths[-self.window_size:]
            self._domain_probs = self._domain_probs[-self.window_size:]
            self._confidences = self._confidences[-self.window_size:]

    def snapshot(self) -> MonitorSnapshot:
        """Take a point-in-time monitoring snapshot.

        Returns:
            MonitorSnapshot with current metrics
        """
        now = time.time() - self._start_time

        # Latency percentiles
        p50, p95, p99 = 0.0, 0.0, 0.0
        if self._latencies:
            sorted_lat = sorted(self._latencies)
            n = len(sorted_lat)
            p50 = sorted_lat[int(n * 0.50)]
            p95 = sorted_lat[min(int(n * 0.95), n - 1)]
            p99 = sorted_lat[min(int(n * 0.99), n - 1)]

        # Expert utilization
        expert_util: dict[str, float] = {}
        if self._domain_probs:
            avg = torch.stack(self._domain_probs[-100:]).mean(dim=0)
            for i, p in enumerate(avg.tolist()):
                expert_util[f"domain_{i}"] = p

        # Halt depth histogram
        halt_hist: dict[int, int] = {}
        for d in self._halt_depths[-100:]:
            halt_hist[d] = halt_hist.get(d, 0) + 1

        # Throughput
        elapsed = max(now, 1e-6)
        tps = self._token_count / elapsed

        # LTM monitoring
        ltm_norm = 0.0
        ltm_drift = 0.0
        episodic_fill = 0.0
        if self.model is not None:
            if hasattr(self.model, "neural_ltm"):
                ltm_norm = self.model.neural_ltm.memory.data.norm().item()
                if self._last_ltm_norm is not None:
                    ltm_drift = abs(ltm_norm - self._last_ltm_norm)
                self._last_ltm_norm = ltm_norm
            if hasattr(self.model, "episodic_memory"):
                count = self.model.episodic_memory.memory_count.item()
                cap = self.model.episodic_memory.capacity
                episodic_fill = count / max(cap, 1)

        # Confidence
        avg_conf = 0.0
        if self._confidences:
            avg_conf = sum(self._confidences[-100:]) / len(self._confidences[-100:])

        return MonitorSnapshot(
            timestamp=now,
            total_requests=self._request_count,
            total_tokens=self._token_count,
            expert_utilization=expert_util,
            halt_depth_histogram=halt_hist,
            latency_p50=p50,
            latency_p95=p95,
            latency_p99=p99,
            episodic_fill_pct=episodic_fill,
            ltm_weight_norm=ltm_norm,
            ltm_weight_drift=ltm_drift,
            tokens_per_sec=tps,
            avg_confidence=avg_conf,
        )

    def reset(self) -> None:
        """Reset all counters."""
        self._request_count = 0
        self._token_count = 0
        self._latencies.clear()
        self._halt_depths.clear()
        self._domain_probs.clear()
        self._confidences.clear()
        self._start_time = time.time()
