"""Layer F — Consistency monitor.

Cross-checks multiple candidate outputs for logical coherence.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class ConsistencyResult:
    """Result of consistency checking."""
    is_consistent: torch.Tensor     # (batch,) — bool
    consistency_score: torch.Tensor # (batch,) — in [0, 1]
    pairwise_scores: torch.Tensor   # (batch, num_pairs) — pairwise agreement


class ConsistencyMonitor(nn.Module):
    """Cross-checks multiple candidate outputs for logical coherence.

    Compares pairs of candidate solutions and determines whether they
    are semantically consistent. Low consistency signals unreliable output.
    """

    def __init__(self, d_model: int, threshold: float = 0.7):
        super().__init__()
        self.threshold = threshold

        self.encoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        # Pairwise comparison
        self.comparator = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

    def forward(self, candidates: list[torch.Tensor]) -> ConsistencyResult:
        """Check consistency across candidates.

        Args:
            candidates: list of (batch, seq_len, d_model) tensors

        Returns:
            ConsistencyResult
        """
        if len(candidates) < 2:
            B = candidates[0].size(0)
            device = candidates[0].device
            return ConsistencyResult(
                is_consistent=torch.ones(B, dtype=torch.bool, device=device),
                consistency_score=torch.ones(B, device=device),
                pairwise_scores=torch.ones(B, 1, device=device),
            )

        # Encode each candidate
        encoded = []
        for c in candidates:
            pooled = self.encoder(c.mean(dim=1))  # (B, D)
            encoded.append(pooled)

        # Pairwise comparisons
        pairwise = []
        for i in range(len(encoded)):
            for j in range(i + 1, len(encoded)):
                pair = torch.cat([encoded[i], encoded[j]], dim=-1)
                score = self.comparator(pair).squeeze(-1)  # (B,)
                pairwise.append(score)

        pairwise_scores = torch.stack(pairwise, dim=1)  # (B, num_pairs)
        consistency_score = pairwise_scores.mean(dim=1)  # (B,)
        is_consistent = consistency_score >= self.threshold

        return ConsistencyResult(
            is_consistent=is_consistent,
            consistency_score=consistency_score,
            pairwise_scores=pairwise_scores,
        )
