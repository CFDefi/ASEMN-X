"""Layer A — Domain detector.

Lightweight classifier that maps pooled embeddings to domain family
probabilities (language, code, math, planning, vision, robotics).
Fed to Tier 1 router.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


DOMAIN_FAMILIES = [
    "language",
    "code",
    "math",
    "planning",
    "vision",
    "robotics",
]


class DomainDetector(nn.Module):
    """Predicts soft probability distribution over domain families."""

    def __init__(self, d_model: int, num_domains: int = 6, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or d_model // 2
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_domains),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            domain_probs: (batch, num_domains) — softmax probabilities
        """
        # Global average pooling over sequence
        pooled = x.mean(dim=1)  # (batch, d_model)
        logits = self.net(pooled)  # (batch, num_domains)
        return F.softmax(logits, dim=-1)
