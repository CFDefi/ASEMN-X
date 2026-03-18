"""Layer A — Difficulty estimator.

Predicts scalar difficulty and uncertainty from pooled embeddings.
Feeds the compute governor to set reasoning depth and expert budgets.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class DifficultyEstimate:
    difficulty: torch.Tensor   # (batch,) in [0, 1]
    uncertainty: torch.Tensor  # (batch,) in [0, 1]


class DifficultyEstimator(nn.Module):
    """Predicts task difficulty and model uncertainty."""

    def __init__(self, d_model: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or d_model // 2
        self.shared = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.difficulty_head = nn.Linear(hidden_dim, 1)
        self.uncertainty_head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> DifficultyEstimate:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            DifficultyEstimate with difficulty and uncertainty in [0, 1]
        """
        pooled = x.mean(dim=1)  # (batch, d_model)
        h = self.shared(pooled)
        difficulty = torch.sigmoid(self.difficulty_head(h).squeeze(-1))
        uncertainty = torch.sigmoid(self.uncertainty_head(h).squeeze(-1))
        return DifficultyEstimate(difficulty=difficulty, uncertainty=uncertainty)
