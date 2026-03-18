"""Layer B — Compression utilities.

Low-rank projections, dynamic token compression, and residual stream
management for efficient cross-layer information flow.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRankProjection(nn.Module):
    """Down-projects hidden states for cheaper cross-layer routing.

    Projects d_model → low_rank_dim → d_model with a bottleneck.
    """

    def __init__(self, d_model: int, low_rank_dim: int = 128):
        super().__init__()
        self.down = nn.Linear(d_model, low_rank_dim, bias=False)
        self.up = nn.Linear(low_rank_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project down and back up.

        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model) — low-rank approximation
        """
        return self.up(self.down(x))

    def project_down(self, x: torch.Tensor) -> torch.Tensor:
        """Only project down for routing/compression."""
        return self.down(x)


class DynamicTokenCompressor(nn.Module):
    """Merges or prunes low-information tokens mid-sequence.

    Uses a learned importance scorer to identify which tokens to keep.
    Low-importance tokens are merged into their nearest high-importance
    neighbor via weighted averaging.
    """

    def __init__(self, d_model: int, merge_ratio: float = 0.5):
        super().__init__()
        self.merge_ratio = merge_ratio
        self.importance_scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            compressed: (batch, new_seq_len, d_model)
            importance: (batch, seq_len) — importance scores
        """
        if self.merge_ratio <= 0.0:
            importance = self.importance_scorer(x).squeeze(-1)
            return x, torch.sigmoid(importance)

        B, T, D = x.shape
        importance = torch.sigmoid(self.importance_scorer(x).squeeze(-1))  # (B, T)

        # Number of tokens to keep
        n_keep = max(1, int(T * (1 - self.merge_ratio)))

        # Select top-k important tokens
        _, keep_idx = importance.topk(n_keep, dim=1, sorted=True)  # (B, n_keep)
        keep_idx, _ = keep_idx.sort(dim=1)  # preserve order

        # Gather kept tokens
        keep_idx_expanded = keep_idx.unsqueeze(-1).expand(-1, -1, D)
        compressed = torch.gather(x, 1, keep_idx_expanded)  # (B, n_keep, D)

        return compressed, importance


class ResidualStreamManager(nn.Module):
    """Manages cross-layer residual highways for information preservation.

    Maintains a running weighted sum of all layer outputs with learnable
    mixing coefficients, preventing information loss across depth.
    """

    def __init__(self, d_model: int, num_layers: int):
        super().__init__()
        self.mix_weights = nn.Parameter(torch.zeros(num_layers))
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        layer_outputs: list[torch.Tensor],
        original_input: torch.Tensor,
    ) -> torch.Tensor:
        """Combine all layer outputs with learned mixing.

        Args:
            layer_outputs: list of (batch, seq_len, d_model)
            original_input: (batch, seq_len, d_model)

        Returns:
            mixed: (batch, seq_len, d_model)
        """
        weights = F.softmax(self.mix_weights, dim=0)
        mixed = original_input
        for w, output in zip(weights, layer_outputs):
            mixed = mixed + w * output
        return self.norm(mixed)
