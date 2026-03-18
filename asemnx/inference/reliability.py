"""Reliability guards and fallback mechanisms for ASEMN-X inference.

Detects and handles:
  - Verifier deadlocks (infinite revision loops)
  - LTM weight divergence
  - Expert collapse
  - Timeout violations
  - Graceful degradation under load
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
class ReliabilityConfig:
    """Configuration for reliability guards."""
    max_wall_clock_sec: float = 10.0       # max time per request
    max_verifier_loops: int = 5            # force accept after N revisions
    ltm_max_weight_norm: float = 100.0     # reset LTM if weights exceed this
    min_expert_entropy: float = 0.1        # alert if routing entropy drops below
    enable_graceful_degradation: bool = True  # disable heavy features under load
    load_threshold_concurrent: int = 4     # concurrent requests before degradation


@dataclass
class HealthStatus:
    """Current model health status."""
    healthy: bool = True
    warnings: list[str] = field(default_factory=list)
    ltm_weight_norm: float = 0.0
    routing_entropy: float = 0.0
    avg_revision_count: float = 0.0
    ltm_reset_count: int = 0


class ReliabilityGuard:
    """Runtime reliability monitor and fallback manager.

    Args:
        model: ASEMNXModel instance
        config: ReliabilityConfig
    """

    def __init__(
        self,
        model: nn.Module,
        config: Optional[ReliabilityConfig] = None,
    ):
        self.model = model
        self.config = config or ReliabilityConfig()
        self._ltm_reset_count = 0
        self._last_clean_ltm_state: Optional[torch.Tensor] = None
        self._revision_counts: list[int] = []
        self._request_times: list[float] = []

    def check_health(self) -> HealthStatus:
        """Run all health checks on the model.

        Returns:
            HealthStatus with current state and any warnings
        """
        status = HealthStatus()
        warnings = []

        # Check LTM weights
        if hasattr(self.model, "neural_ltm"):
            ltm_norm = self.model.neural_ltm.memory.data.norm().item()
            status.ltm_weight_norm = ltm_norm
            if ltm_norm > self.config.ltm_max_weight_norm:
                warnings.append(f"LTM weight norm too high: {ltm_norm:.1f}")
                self._reset_ltm()

            # Check for NaN/Inf
            if torch.isnan(self.model.neural_ltm.memory.data).any():
                warnings.append("LTM contains NaN values")
                self._reset_ltm()
            if torch.isinf(self.model.neural_ltm.memory.data).any():
                warnings.append("LTM contains Inf values")
                self._reset_ltm()

        # Check revision counts
        if self._revision_counts:
            avg_rev = sum(self._revision_counts[-100:]) / len(self._revision_counts[-100:])
            status.avg_revision_count = avg_rev
            if avg_rev > self.config.max_verifier_loops * 0.8:
                warnings.append(f"Avg revision count near limit: {avg_rev:.1f}")

        status.warnings = warnings
        status.healthy = len(warnings) == 0
        status.ltm_reset_count = self._ltm_reset_count
        return status

    def _reset_ltm(self) -> None:
        """Reset LTM weights to last known clean state or zero."""
        if hasattr(self.model, "neural_ltm"):
            if self._last_clean_ltm_state is not None:
                self.model.neural_ltm.memory.data.copy_(self._last_clean_ltm_state)
                logger.warning("LTM reset to last clean state")
            else:
                nn.init.xavier_uniform_(self.model.neural_ltm.memory.data)
                logger.warning("LTM reset to xavier init")
            self._ltm_reset_count += 1

    def save_clean_ltm_state(self) -> None:
        """Snapshot current LTM weights as 'clean' for future resets."""
        if hasattr(self.model, "neural_ltm"):
            self._last_clean_ltm_state = self.model.neural_ltm.memory.data.clone()

    def check_expert_health(self, domain_probs: torch.Tensor) -> list[str]:
        """Check expert routing for collapse.

        Args:
            domain_probs: (num_domains,) probability distribution

        Returns:
            List of warning messages (empty if healthy)
        """
        warnings = []
        entropy = -(domain_probs * (domain_probs + 1e-8).log()).sum().item()

        if entropy < self.config.min_expert_entropy:
            warnings.append(
                f"Expert routing entropy collapsed: {entropy:.4f} "
                f"(threshold: {self.config.min_expert_entropy})"
            )

        # Check for dead experts (< 1% utilization)
        for i, p in enumerate(domain_probs.tolist()):
            if p < 0.01:
                warnings.append(f"Expert family {i} is nearly dead: {p:.4f}")

        return warnings

    def get_degraded_budget(self, current_concurrent: int) -> Optional[dict]:
        """Return degraded budget overrides if under heavy load.

        Args:
            current_concurrent: number of in-flight requests

        Returns:
            Dict of budget overrides, or None if no degradation needed
        """
        if not self.config.enable_graceful_degradation:
            return None

        if current_concurrent < self.config.load_threshold_concurrent:
            return None

        # Progressive degradation
        load_factor = current_concurrent / self.config.load_threshold_concurrent

        overrides = {}
        if load_factor > 1.5:
            overrides["enable_tree_search"] = False
            overrides["enable_world_model"] = False
            overrides["num_candidates"] = 1
            logger.info("Degradation: disabled tree search, world model, multi-candidate")

        if load_factor > 2.0:
            overrides["enable_verifier"] = False
            overrides["reasoning_steps"] = 1
            logger.info("Degradation: disabled verifier, minimal reasoning")

        return overrides if overrides else None

    def wrap_generate(
        self,
        generate_fn,
        input_ids: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Wrap a generation call with timeout and health checks.

        Args:
            generate_fn: model.generate or similar
            input_ids: prompt token IDs
            **kwargs: passed to generate_fn

        Returns:
            Generated token IDs
        """
        t0 = time.time()

        # Pre-check health
        health = self.check_health()
        if not health.healthy:
            for w in health.warnings:
                logger.warning(f"Pre-generate health warning: {w}")

        # Generate with timeout awareness
        result = generate_fn(input_ids, **kwargs)

        elapsed = time.time() - t0
        self._request_times.append(elapsed)

        if elapsed > self.config.max_wall_clock_sec:
            logger.warning(
                f"Request exceeded timeout: {elapsed:.1f}s > "
                f"{self.config.max_wall_clock_sec}s"
            )

        return result
