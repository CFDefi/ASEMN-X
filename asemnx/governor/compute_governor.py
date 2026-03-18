"""Adaptive inference governor — compute budget controller.

Predicts difficulty + uncertainty → produces inference budget that
controls reasoning depth, expert tier, retrieval, and verification.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass

from ..perception.difficulty_estimator import DifficultyEstimate


@dataclass
class InferenceBudget:
    """Inference budget allocated by the governor."""
    reasoning_steps: int          # how many recurrent reasoning steps
    use_heavy_experts: bool       # activate heavy experts
    enable_retrieval: bool        # activate retrieval system
    enable_verifier: bool         # activate verification loop
    enable_tree_search: bool      # activate beam/tree search
    num_candidates: int           # how many candidates to generate
    enable_world_model: bool      # activate world-model rollout


class ComputeGovernor(nn.Module):
    """Controls how much compute the model spends per input.

    Easy tasks → minimal pipeline (small core, no deep recurrence)
    Hard tasks → full pipeline (long reasoning, heavy experts, verifier)

    Budget decisions based on:
        - Predicted difficulty
        - Model uncertainty
        - Expected value of extra computation
    """

    def __init__(
        self,
        difficulty_thresholds: list[float] | None = None,
        min_reasoning_steps: int = 1,
        max_reasoning_steps: int = 8,
        enable_verifier_threshold: float = 0.5,
    ):
        super().__init__()
        self.thresholds = difficulty_thresholds or [0.3, 0.7]
        self.min_steps = min_reasoning_steps
        self.max_steps = max_reasoning_steps
        self.verify_threshold = enable_verifier_threshold

    def forward(self, estimate: DifficultyEstimate) -> list[InferenceBudget]:
        """Allocate budgets for each sample in the batch.

        Args:
            estimate: DifficultyEstimate with difficulty and uncertainty

        Returns:
            List of InferenceBudget, one per batch element
        """
        batch_size = estimate.difficulty.size(0)
        budgets = []

        for i in range(batch_size):
            diff = estimate.difficulty[i].item()
            unc = estimate.uncertainty[i].item()

            # Combined signal
            signal = 0.7 * diff + 0.3 * unc

            if signal < self.thresholds[0]:
                # Easy
                budget = InferenceBudget(
                    reasoning_steps=self.min_steps,
                    use_heavy_experts=False,
                    enable_retrieval=False,
                    enable_verifier=False,
                    enable_tree_search=False,
                    num_candidates=1,
                    enable_world_model=False,
                )
            elif signal < self.thresholds[1]:
                # Medium
                steps = self.min_steps + int((self.max_steps - self.min_steps) * 0.5)
                budget = InferenceBudget(
                    reasoning_steps=steps,
                    use_heavy_experts=True,
                    enable_retrieval=True,
                    enable_verifier=False,
                    enable_tree_search=False,
                    num_candidates=1,
                    enable_world_model=False,
                )
            else:
                # Hard
                budget = InferenceBudget(
                    reasoning_steps=self.max_steps,
                    use_heavy_experts=True,
                    enable_retrieval=True,
                    enable_verifier=True,
                    enable_tree_search=True,
                    num_candidates=3,
                    enable_world_model=True,
                )

            budgets.append(budget)

        return budgets

    def aggregate_budget(self, budgets: list[InferenceBudget]) -> InferenceBudget:
        """Aggregate per-sample budgets into a batch-level budget.

        Takes the maximum/most-expensive setting across all samples.
        """
        return InferenceBudget(
            reasoning_steps=max(b.reasoning_steps for b in budgets),
            use_heavy_experts=any(b.use_heavy_experts for b in budgets),
            enable_retrieval=any(b.enable_retrieval for b in budgets),
            enable_verifier=any(b.enable_verifier for b in budgets),
            enable_tree_search=any(b.enable_tree_search for b in budgets),
            num_candidates=max(b.num_candidates for b in budgets),
            enable_world_model=any(b.enable_world_model for b in budgets),
        )
