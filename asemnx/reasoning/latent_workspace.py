"""Layer D — Latent reasoning workspace.

Hidden-state buffer that accumulates reasoning state. Provides
read/write interface for recurrent reasoning steps.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LatentWorkspace(nn.Module):
    """Recurrent hidden workspace for latent reasoning.

    Maintains a set of learnable workspace slots that get updated
    through reasoning iterations. Acts as a scratchpad that reasoning
    operations read from and write to.
    """

    def __init__(self, d_model: int, num_slots: int = 32):
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots

        # Learnable initial workspace state
        self.initial_state = nn.Parameter(torch.randn(1, num_slots, d_model) * 0.02)

        # Read/write gates
        self.read_proj = nn.Linear(d_model, d_model, bias=False)
        self.write_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.write_update = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Tanh(),
        )
        self.norm = nn.LayerNorm(d_model)

    def initialize(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Create fresh workspace state for a batch.

        Returns:
            workspace: (batch, num_slots, d_model)
        """
        return self.initial_state.expand(batch_size, -1, -1).clone()

    def read(self, workspace: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        """Attention-based read from workspace.

        Args:
            workspace: (batch, num_slots, d_model)
            query: (batch, seq_len, d_model)

        Returns:
            retrieved: (batch, seq_len, d_model)
        """
        q = self.read_proj(query)  # (B, T, D)
        # Attention: query attends to workspace slots
        attn = torch.matmul(q, workspace.transpose(-2, -1)) / (self.d_model ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        retrieved = torch.matmul(attn, workspace)
        return self.norm(retrieved)

    def write(
        self,
        workspace: torch.Tensor,
        update: torch.Tensor,
    ) -> torch.Tensor:
        """Gated write to workspace.

        Args:
            workspace: (batch, num_slots, d_model)
            update: (batch, num_slots, d_model) — proposed update

        Returns:
            new_workspace: (batch, num_slots, d_model)
        """
        combined = torch.cat([workspace, update], dim=-1)
        gate = self.write_gate(combined)
        candidate = self.write_update(combined)
        new_workspace = (1 - gate) * workspace + gate * candidate
        return self.norm(new_workspace)
