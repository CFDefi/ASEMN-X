"""Layer E — Summary compressor.

Distills long context into compressed memory tokens for feeding
episodic and neural long-term memory.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SummaryCompressor(nn.Module):
    """Compresses long sequences into a fixed number of summary tokens.

    Uses learnable summary queries that cross-attend to the input
    sequence, producing compressed representations.
    """

    def __init__(
        self,
        d_model: int,
        compress_ratio: int = 4,
        num_heads: int = 4,
    ):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.d_model = d_model

        # Cross-attention for compression
        self.compress_attn = nn.MultiheadAttention(
            d_model, num_heads, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compress sequence by compress_ratio.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            compressed: (batch, seq_len // compress_ratio, d_model)
        """
        B, T, D = x.shape
        num_summaries = max(1, T // self.compress_ratio)

        # Create summary queries via adaptive pooling
        # Pool the input to create initial summary queries
        queries = F.adaptive_avg_pool1d(
            x.transpose(1, 2), num_summaries
        ).transpose(1, 2)  # (B, num_summaries, D)

        # Cross-attend from queries to full input
        compressed, _ = self.compress_attn(queries, x, x)
        compressed = self.norm(queries + compressed)

        # FFN
        compressed = self.ffn_norm(compressed + self.ffn(compressed))

        return compressed
