"""Layer E — Titans-style neural long-term memory.

A trainable memory module that complements short-term attention.
Updated at test time via surprise-gated gradient steps.
Reads via cross-attention from backbone hidden states.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NeuralLongTermMemory(nn.Module):
    """Titans-inspired trainable long-term memory.

    Key properties:
        - Trainable memory parameters updated at test time
        - Surprise-gated updates: bigger updates for unexpected inputs
        - Cross-attention read interface
        - Persistent across sequences within a session
    """

    def __init__(
        self,
        d_model: int,
        memory_size: int = 1024,
        ltm_lr: float = 0.001,
        num_read_heads: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.memory_size = memory_size
        self.ltm_lr = ltm_lr

        # Trainable memory matrix
        self.memory = nn.Parameter(torch.randn(memory_size, d_model) * 0.02)

        # Surprise estimator (for gated updates)
        self.surprise_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

        # Cross-attention read
        self.read_attn = nn.MultiheadAttention(
            d_model, num_read_heads, batch_first=True
        )
        self.read_norm = nn.LayerNorm(d_model)

        # Write projection
        self.write_proj = nn.Linear(d_model, d_model)
        self.write_key = nn.Linear(d_model, d_model, bias=False)

    def read(self, query: torch.Tensor) -> torch.Tensor:
        """Read from long-term memory via cross-attention.

        Args:
            query: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        B = query.size(0)
        # Expand memory for batch
        mem = self.memory.unsqueeze(0).expand(B, -1, -1)  # (B, M, D)

        attn_out, _ = self.read_attn(query, mem, mem)
        return self.read_norm(query + attn_out)

    @torch.no_grad()
    def write(self, x: torch.Tensor) -> torch.Tensor:
        """Update memory at test time using surprise-gated gradient.

        Higher surprise → bigger update. This allows the memory to
        learn from unexpected inputs without backprop through the
        main model.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            surprise: (batch,) — average surprise scores
        """
        # Compute surprise
        surprise = self.surprise_net(x.detach())  # (B, T, 1)
        avg_surprise = surprise.mean(dim=(1, 2))  # (B,)

        # Compute write signal
        write_signal = self.write_proj(x.detach())  # (B, T, D)
        write_keys = self.write_key(x.detach())     # (B, T, D)

        # Weighted by surprise
        weighted_signal = write_signal * surprise  # (B, T, D)

        # Compute attention-weighted update to memory
        # Similarity between write keys and memory
        mem = self.memory.unsqueeze(0)  # (1, M, D)
        sim = torch.matmul(write_keys, mem.squeeze(0).t())  # (B, T, M)
        attn = F.softmax(sim / (self.d_model ** 0.5), dim=-1)  # (B, T, M)

        # Update: memory += lr * attention^T @ weighted_signal
        update = torch.matmul(attn.transpose(-2, -1), weighted_signal)  # (B, M, D)
        update = update.mean(dim=0)  # average across batch (M, D)

        self.memory.data += self.ltm_lr * update

        return avg_surprise

    def compress_and_store(self, x: torch.Tensor) -> torch.Tensor:
        """Compress input and store in memory (training-time path).

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            compressed: (batch, d_model) — compressed representation
        """
        compressed = x.mean(dim=1)  # simple average pooling
        self.write(x)
        return compressed
