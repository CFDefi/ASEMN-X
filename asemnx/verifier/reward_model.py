"""Layer F — Reward reasoning model.

Scores candidate answers on both process (step-by-step) and
outcome (final answer) quality. Supports per-step process rewards.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class RewardOutput:
    """Reward scores for a candidate."""
    outcome_score: torch.Tensor    # (batch,) — final answer quality
    process_scores: torch.Tensor   # (batch, seq_len) — per-step quality
    combined_score: torch.Tensor   # (batch,) — weighted combination


class RewardReasoningModel(nn.Module):
    """Scores candidate answers on process and outcome quality.

    Trained to distinguish good reasoning traces from bad ones.
    Used for reranking candidates and guiding the verify loop.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 256,
        process_weight: float = 0.3,
    ):
        super().__init__()
        self.process_weight = process_weight

        # Shared encoder
        self.encoder = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        # Outcome head (global score)
        self.outcome_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Process head (per-token/step score)
        self.process_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> RewardOutput:
        """
        Args:
            x: (batch, seq_len, d_model) — reasoning trace / candidate

        Returns:
            RewardOutput with outcome, process, and combined scores
        """
        encoded = self.encoder(x)  # (B, T, hidden_dim)

        # Outcome: pool then score
        pooled = encoded.mean(dim=1)
        outcome = torch.tanh(self.outcome_head(pooled).squeeze(-1))  # (B,)

        # Process: score each step
        process = torch.tanh(self.process_head(encoded).squeeze(-1))  # (B, T)

        # Combined
        combined = (
            (1 - self.process_weight) * outcome
            + self.process_weight * process.mean(dim=-1)
        )

        return RewardOutput(
            outcome_score=outcome,
            process_scores=process,
            combined_score=combined,
        )

    def rerank(self, candidates: list[torch.Tensor]) -> tuple[int, torch.Tensor]:
        """Rerank multiple candidates and return the best.

        Args:
            candidates: list of (batch, seq_len, d_model) tensors

        Returns:
            best_idx: index of best candidate
            scores: (num_candidates,) — combined scores
        """
        scores = []
        for c in candidates:
            reward = self.forward(c)
            scores.append(reward.combined_score.mean())
        scores_t = torch.stack(scores)
        best_idx = scores_t.argmax().item()
        return best_idx, scores_t
