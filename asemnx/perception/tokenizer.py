"""Layer A — Tokenizer and modality encoder.

Wraps text tokenization (BPE-style indices → embeddings) and provides a
unified API for future image/audio patch embedders.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from dataclasses import dataclass


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) generator."""

    def __init__(self, dim: int, max_seq_len: int = 8192, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        self.register_buffer("cos_cache", emb.cos(), persistent=False)
        self.register_buffer("sin_cache", emb.sin(), persistent=False)

    def forward(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cos, sin) each of shape (seq_len, dim)."""
        return self.cos_cache[:seq_len], self.sin_cache[:seq_len]


class ModalityEncoder(nn.Module):
    """Unified input encoder.

    Currently supports text (token ids → embeddings).
    Extensible to image patches and audio spectrograms via additional heads.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.rope = RotaryEmbedding(d_model, max_seq_len)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model)

        # Scaling factor for embeddings
        self._embed_scale = math.sqrt(d_model)

    def forward(
        self,
        input_ids: torch.Tensor,  # (batch, seq_len)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode input tokens.

        Returns:
            x: (batch, seq_len, d_model) — embedded + normed
            cos: (seq_len, d_model) — RoPE cosines
            sin: (seq_len, d_model) — RoPE sines
        """
        seq_len = input_ids.size(1)
        x = self.token_embedding(input_ids) * self._embed_scale
        x = self.layer_norm(self.dropout(x))
        cos, sin = self.rope(seq_len)
        return x, cos, sin
