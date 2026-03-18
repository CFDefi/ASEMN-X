"""Layer F — Symbolic checker.

Rule and constraint evaluator over structured output.
Returns pass/fail status and violation details.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class CheckResult:
    """Result of symbolic constraint checking."""
    passed: torch.Tensor          # (batch,) — bool
    confidence: torch.Tensor      # (batch,) — confidence in check
    violation_logits: torch.Tensor  # (batch, num_rules) — per-rule violation scores


class SymbolicChecker(nn.Module):
    """Learned constraint/logic checker.

    Evaluates a set of implicit rules over the model's output state
    and flags potential violations. In a full system this would
    integrate with explicit symbolic solvers; here it's a neural
    approximation for differentiable training.
    """

    def __init__(self, d_model: int, num_rules: int = 16):
        super().__init__()
        self.num_rules = num_rules

        self.encoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        # Per-rule violation detectors
        self.rule_heads = nn.Linear(d_model, num_rules)
        # Overall pass/fail
        self.verdict = nn.Linear(num_rules, 1)

    def forward(self, x: torch.Tensor) -> CheckResult:
        """
        Args:
            x: (batch, seq_len, d_model) — model output state

        Returns:
            CheckResult with pass/fail, confidence, and per-rule scores
        """
        pooled = self.encoder(x.mean(dim=1))       # (B, D)
        violation_logits = self.rule_heads(pooled)  # (B, num_rules)
        violation_probs = torch.sigmoid(violation_logits)

        # Pass if max violation probability is below threshold
        max_violation = violation_probs.max(dim=-1).values
        passed = max_violation < 0.5
        confidence = 1.0 - max_violation

        return CheckResult(
            passed=passed,
            confidence=confidence,
            violation_logits=violation_logits,
        )
