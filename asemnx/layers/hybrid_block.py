"""Layer B — Hybrid macro-block and backbone.

Alternates Attention → SSM in repeated macro-blocks with shared FFN.
The backbone stacks N macro-blocks: [Attn → SSM → Attn → SSM → …]
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional

from .attention import MultiHeadAttention
from .ssm import SelectiveSSM


class FeedForward(nn.Module):
    """SwiGLU-style feed-forward network."""

    def __init__(self, d_model: int, expand: int = 4, dropout: float = 0.1):
        super().__init__()
        hidden = d_model * expand
        self.w1 = nn.Linear(d_model, hidden, bias=False)
        self.w2 = nn.Linear(hidden, d_model, bias=False)
        self.w3 = nn.Linear(d_model, hidden, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(nn.functional.silu(self.w1(x)) * self.w3(x)))


class HybridMacroBlock(nn.Module):
    """One Attention layer + one SSM layer + shared SwiGLU FFN.

    Each sub-layer has pre-norm (RMSNorm) and residual connections.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        head_dim: int = 64,
        num_kv_heads: int = 8,
        d_state: int = 16,
        d_conv: int = 4,
        ssm_expand: int = 2,
        ffn_expand: int = 4,
        dropout: float = 0.1,
        use_rope: bool = True,
    ):
        super().__init__()
        # Attention sub-layer
        self.attn_norm = nn.RMSNorm(d_model)
        self.attention = MultiHeadAttention(
            d_model, num_heads, head_dim, num_kv_heads, dropout, use_rope
        )

        # SSM sub-layer
        self.ssm_norm = nn.RMSNorm(d_model)
        self.ssm = SelectiveSSM(d_model, d_state, d_conv, ssm_expand, dropout)

        # Shared FFN
        self.ffn_norm = nn.RMSNorm(d_model)
        self.ffn = FeedForward(d_model, ffn_expand, dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        cached_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            x: (batch, seq_len, d_model) — transformed
            new_kv: cached key-values from attention
        """
        # Attention with pre-norm + residual
        normed = self.attn_norm(x)
        attn_out, new_kv = self.attention(normed, cos, sin, mask, cached_kv=cached_kv)
        x = x + attn_out

        # SSM with pre-norm (SSM handles its own residual internally)
        x = self.ssm(self.ssm_norm(x))

        # FFN with pre-norm + residual
        x = x + self.ffn(self.ffn_norm(x))

        return x, new_kv


class HybridBackbone(nn.Module):
    """Full backbone: stacks N HybridMacroBlocks.

    Architecture: [Attn+SSM+FFN] × num_macro_blocks
    Cross-layer residual highway connects every block's output to a
    running residual stream.
    """

    def __init__(
        self,
        d_model: int,
        num_macro_blocks: int = 6,
        num_heads: int = 8,
        head_dim: int = 64,
        num_kv_heads: int = 8,
        d_state: int = 16,
        d_conv: int = 4,
        ssm_expand: int = 2,
        ffn_expand: int = 4,
        dropout: float = 0.1,
        use_rope: bool = True,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            HybridMacroBlock(
                d_model, num_heads, head_dim, num_kv_heads,
                d_state, d_conv, ssm_expand, ffn_expand, dropout, use_rope,
            )
            for _ in range(num_macro_blocks)
        ])
        # Cross-layer residual gate
        self.residual_gates = nn.ParameterList([
            nn.Parameter(torch.ones(1) * 0.1)
            for _ in range(num_macro_blocks)
        ])
        self.final_norm = nn.RMSNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            x: final hidden states (batch, seq_len, d_model)
            all_kv: list of (K, V) tuples per block (for caching)
        """
        residual_stream = x
        all_kv = []

        for block, gate in zip(self.blocks, self.residual_gates):
            x, kv = block(x, cos, sin, mask)
            # Cross-layer residual highway
            residual_stream = residual_stream + gate * x
            x = residual_stream
            all_kv.append(kv)

        x = self.final_norm(x)
        return x, all_kv
