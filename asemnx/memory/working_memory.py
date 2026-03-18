"""Layer E — Working memory.

Wraps the current attention window's KV states as the model's
short-term working memory with read/write access.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class WorkingMemory(nn.Module):
    """Short-term attention-based working memory.

    Stores the most recent hidden states in a fixed-size buffer,
    providing slot-based read and write operations.
    """

    def __init__(self, d_model: int, num_slots: int = 512, num_heads: int = 4):
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots

        # Multi-head cross-attention for reading
        self.read_attn = nn.MultiheadAttention(
            d_model, num_heads, batch_first=True
        )
        self.read_norm = nn.LayerNorm(d_model)

        # Write gate
        self.write_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.write_norm = nn.LayerNorm(d_model)

    def initialize(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Create empty working memory buffer.

        Returns:
            memory: (batch, num_slots, d_model) — zeros
        """
        return torch.zeros(batch_size, self.num_slots, self.d_model, device=device)

    def read(self, memory: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Read from working memory via cross-attention.

        Args:
            memory: (batch, num_slots, d_model)
            query: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        attn_out, _ = self.read_attn(query, memory, memory)
        return self.read_norm(query + attn_out)

    def write(
        self, memory: torch.Tensor, new_content: torch.Tensor
    ) -> torch.Tensor:
        """Write new content to working memory with gating.

        New content overwrites oldest slots (FIFO) with gated mixing.

        Args:
            memory: (batch, num_slots, d_model)
            new_content: (batch, write_len, d_model) — content to write

        Returns:
            updated_memory: (batch, num_slots, d_model)
        """
        B, S, D = memory.shape
        W = new_content.size(1)

        if W >= S:
            # If new content is larger than memory, take the most recent
            return self.write_norm(new_content[:, -S:])

        # Gate mixing for the overwritten portion
        old_portion = memory[:, :W]
        combined = torch.cat([old_portion, new_content], dim=-1)
        gate = self.write_gate(combined)
        updated = gate * new_content + (1 - gate) * old_portion

        # Shift: move remaining old memory forward
        result = torch.cat([memory[:, W:], updated], dim=1)
        return self.write_norm(result)
