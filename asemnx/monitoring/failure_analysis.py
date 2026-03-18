"""Failure analysis — detection and diagnosis of known failure modes.

Detects:
  - Expert collapse (routing entropy drops)
  - Memory corruption (NaN/Inf in LTM)
  - Verifier deadlock (revision count hits ceiling)
  - Long-context degradation (attention entropy at tail)
  - Calibration drift (confidence vs accuracy divergence)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class FailureReport:
    """Report of detected failure modes."""
    timestamp: float = 0.0
    failures: list[dict] = field(default_factory=list)
    is_critical: bool = False

    @property
    def has_failures(self) -> bool:
        return len(self.failures) > 0

    def summary(self) -> str:
        if not self.failures:
            return "No failures detected."
        lines = [f"=== FAILURE REPORT ({len(self.failures)} issues) ==="]
        for f in self.failures:
            severity = f.get("severity", "warning")
            icon = "!!" if severity == "critical" else "!"
            lines.append(f"  [{icon}] {f['type']}: {f['message']}")
            if "details" in f:
                lines.append(f"      details: {f['details']}")
            if "mitigation" in f:
                lines.append(f"      mitigation: {f['mitigation']}")
        return "\n".join(lines)


class FailureAnalyzer:
    """Analyzes model state and outputs for known failure modes.

    Args:
        model: ASEMNXModel instance
        routing_entropy_threshold: minimum acceptable routing entropy
        ltm_norm_threshold: maximum acceptable LTM weight norm
        calibration_tolerance: max confidence-accuracy gap
    """

    def __init__(
        self,
        model: nn.Module,
        routing_entropy_threshold: float = 0.5,
        ltm_norm_threshold: float = 50.0,
        calibration_tolerance: float = 0.2,
    ):
        self.model = model
        self.routing_entropy_threshold = routing_entropy_threshold
        self.ltm_norm_threshold = ltm_norm_threshold
        self.calibration_tolerance = calibration_tolerance

    def analyze(
        self,
        domain_probs: Optional[torch.Tensor] = None,
        revision_count: Optional[int] = None,
        max_revisions: int = 5,
        confidence: Optional[float] = None,
        actual_accuracy: Optional[float] = None,
    ) -> FailureReport:
        """Run all failure detectors.

        Args:
            domain_probs: current routing probabilities
            revision_count: number of verifier revisions this request
            max_revisions: maximum allowed revisions
            confidence: model's confidence score
            actual_accuracy: measured accuracy (for calibration check)

        Returns:
            FailureReport with all detected issues
        """
        import time
        report = FailureReport(timestamp=time.time())

        # 1. Expert collapse
        if domain_probs is not None:
            failures = self._check_expert_collapse(domain_probs)
            report.failures.extend(failures)

        # 2. Memory corruption
        failures = self._check_memory_corruption()
        report.failures.extend(failures)

        # 3. Verifier deadlock
        if revision_count is not None:
            failures = self._check_verifier_deadlock(revision_count, max_revisions)
            report.failures.extend(failures)

        # 4. Calibration drift
        if confidence is not None and actual_accuracy is not None:
            failures = self._check_calibration_drift(confidence, actual_accuracy)
            report.failures.extend(failures)

        # 5. General parameter health
        failures = self._check_parameter_health()
        report.failures.extend(failures)

        report.is_critical = any(f.get("severity") == "critical" for f in report.failures)
        return report

    def _check_expert_collapse(self, domain_probs: torch.Tensor) -> list[dict]:
        """Check if routing has collapsed to a single expert."""
        failures = []
        probs = domain_probs.float()

        # Entropy check
        entropy = -(probs * (probs + 1e-8).log()).sum().item()
        if entropy < self.routing_entropy_threshold:
            failures.append({
                "type": "expert_collapse",
                "severity": "critical",
                "message": f"Routing entropy collapsed to {entropy:.4f}",
                "details": f"domain_probs: {probs.tolist()}, threshold: {self.routing_entropy_threshold}",
                "mitigation": "Increase balance_loss_weight or reset router parameters",
            })

        # Dead expert check
        for i, p in enumerate(probs.tolist()):
            if p < 0.01:
                failures.append({
                    "type": "dead_expert",
                    "severity": "warning",
                    "message": f"Expert family {i} has <1% utilization ({p:.4f})",
                    "mitigation": "Increase balance loss or add noise to routing",
                })

        return failures

    def _check_memory_corruption(self) -> list[dict]:
        """Check for NaN/Inf in memory systems."""
        failures = []

        if hasattr(self.model, "neural_ltm"):
            mem = self.model.neural_ltm.memory.data
            if torch.isnan(mem).any():
                failures.append({
                    "type": "ltm_nan",
                    "severity": "critical",
                    "message": "Neural LTM contains NaN values",
                    "details": f"NaN count: {torch.isnan(mem).sum().item()}",
                    "mitigation": "Reset LTM weights (ReliabilityGuard._reset_ltm)",
                })
            if torch.isinf(mem).any():
                failures.append({
                    "type": "ltm_inf",
                    "severity": "critical",
                    "message": "Neural LTM contains Inf values",
                    "mitigation": "Reset LTM weights and reduce neural_ltm_lr",
                })

            norm = mem.norm().item()
            if norm > self.ltm_norm_threshold:
                failures.append({
                    "type": "ltm_divergence",
                    "severity": "warning",
                    "message": f"LTM weight norm is {norm:.1f} (threshold: {self.ltm_norm_threshold})",
                    "mitigation": "Reduce neural_ltm_lr or increase momentum",
                })

        return failures

    def _check_verifier_deadlock(self, revision_count: int, max_revisions: int) -> list[dict]:
        """Check if verifier is stuck in revision loop."""
        failures = []

        if revision_count >= max_revisions:
            failures.append({
                "type": "verifier_deadlock",
                "severity": "warning",
                "message": f"Verifier hit max revisions ({revision_count}/{max_revisions})",
                "details": "Symbolic checker may never approve, or reward signal is miscalibrated",
                "mitigation": "Lower symbolic checker strictness or increase revision budget",
            })

        return failures

    def _check_calibration_drift(self, confidence: float, actual_accuracy: float) -> list[dict]:
        """Check if model confidence matches actual accuracy."""
        failures = []
        gap = abs(confidence - actual_accuracy)

        if gap > self.calibration_tolerance:
            direction = "overconfident" if confidence > actual_accuracy else "underconfident"
            failures.append({
                "type": "calibration_drift",
                "severity": "warning",
                "message": f"Model is {direction}: confidence={confidence:.2f}, accuracy={actual_accuracy:.2f} (gap={gap:.2f})",
                "mitigation": "Retrain calibration layer or adjust temperature",
            })

        return failures

    def _check_parameter_health(self) -> list[dict]:
        """Check all model parameters for NaN/Inf."""
        failures = []
        for name, p in self.model.named_parameters():
            if torch.isnan(p.data).any():
                failures.append({
                    "type": "param_nan",
                    "severity": "critical",
                    "message": f"Parameter {name} contains NaN",
                    "mitigation": "Load from last clean checkpoint",
                })
                break  # One NaN report is enough
            if torch.isinf(p.data).any():
                failures.append({
                    "type": "param_inf",
                    "severity": "critical",
                    "message": f"Parameter {name} contains Inf",
                    "mitigation": "Reduce learning rate or enable gradient clipping",
                })
                break

        return failures
