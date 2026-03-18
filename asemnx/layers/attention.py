"""Layer B — Multi-head attention block.

Scaled dot-product attention with RoPE, optional GQA, and causal masking.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def _apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embeddings.

    Args:
        x: (batch, heads, seq_len, head_dim)
        cos, sin: (seq_len, rope_dim) — may be larger than head_dim
    """
    head_dim = x.shape[-1]
    seq_len = x.shape[-2]

    # Slice RoPE to match head_dim (RoPE may be d_model-sized)
    cos = cos[:seq_len, :head_dim].unsqueeze(0).unsqueeze(0)  # (1, 1, seq, head_dim)
    sin = sin[:seq_len, :head_dim].unsqueeze(0).unsqueeze(0)

    # Split into halves for rotation
    half = head_dim // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos1, cos2 = cos[..., :half], cos[..., half:]
    sin1, sin2 = sin[..., :half], sin[..., half:]
    return torch.cat(
        [x1 * cos1 - x2 * sin1, x2 * cos2 + x1 * sin2], dim=-1
    )


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Features:
        - RoPE positional encoding
        - GQA-ready (num_kv_heads < num_heads)
        - Causal masking
        - Optional cross-attention
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int = 8,
        head_dim: int = 64,
        num_kv_heads: int | None = None,
        dropout: float = 0.1,
        use_rope: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.num_kv_heads = num_kv_heads or num_heads
        self.use_rope = use_rope
        self.scale = head_dim ** -0.5

        assert num_heads % self.num_kv_heads == 0, \
            "num_heads must be divisible by num_kv_heads for GQA"
        self.kv_group_size = num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(d_model, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, self.num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, self.num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        kv_source: Optional[torch.Tensor] = None,
        cached_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: (batch, seq_len, d_model)
            cos, sin: RoPE tensors
            mask: optional attention mask
            kv_source: if provided, used for cross-attention K/V
            cached_kv: (cached_keys, cached_values) for inference

        Returns:
            output: (batch, seq_len, d_model)
            new_kv: (keys, values) for caching
        """
        B, T, _ = x.shape
        kv_input = kv_source if kv_source is not None else x

        # Project Q, K, V
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        S = kv_input.size(1)
        k = self.k_proj(kv_input).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_input).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        if self.use_rope and cos is not None and sin is not None:
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)

        # Concatenate with cached KV
        if cached_kv is not None:
            ck, cv = cached_kv
            k = torch.cat([ck, k], dim=2)
            v = torch.cat([cv, v], dim=2)
        new_kv = (k, v)

        # GQA: repeat KV heads to match Q heads
        if self.kv_group_size > 1:
            k = k.repeat_interleave(self.kv_group_size, dim=1)
            v = v.repeat_interleave(self.kv_group_size, dim=1)

        # Compute attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Causal mask
        if mask is None:
            # Auto-generate causal mask
            kv_len = k.size(2)
            causal = torch.triu(
                torch.ones(T, kv_len, device=x.device, dtype=torch.bool),
                diagonal=kv_len - T + 1,
            )
            attn = attn.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        else:
            attn = attn.masked_fill(mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # (B, heads, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_dim)
        out = self.resid_dropout(self.o_proj(out))

        return out, new_kv
