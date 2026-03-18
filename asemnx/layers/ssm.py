"""Layer B — Selective State-Space Model (Mamba-style SSM) block.

Linear-complexity sequence modeling via input-dependent state transitions.
State matrices A, B, C, and step size Δ are all data-dependent.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SelectiveSSM(nn.Module):
    """Mamba-style selective state-space block.

    Key properties:
        - Input-dependent gating of (A, B, C, Δ) matrices
        - Linear complexity in sequence length
        - 1D causal convolution for local context
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand_factor: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand_factor

        # Input projection (expand to inner dim * 2 for gate)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 1D causal convolution
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner,
        )

        # SSM parameter projections (input-dependent)
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)  # B, C, dt

        # Learnable log(A) — initialized to HiPPO-like values
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))

        # D skip connection parameter
        self.D = nn.Parameter(torch.ones(self.d_inner))

        # Output projection
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def _ssm_scan(
        self,
        x: torch.Tensor,    # (B, L, D_inner)
        A: torch.Tensor,     # (D_inner, d_state)
        B: torch.Tensor,     # (B, L, d_state)
        C: torch.Tensor,     # (B, L, d_state)
        dt: torch.Tensor,    # (B, L, D_inner)
    ) -> torch.Tensor:
        """Parallel-scan-compatible selective SSM.

        For clarity this is the sequential version; a real deployment
        would use a parallel scan (e.g. associative scan) for speed.
        """
        batch, seq_len, d_inner = x.shape
        d_state = A.shape[1]

        # Discretize A using dt: A_bar = exp(dt * A)
        # dt: (B, L, D_inner) -> (B, L, D_inner, 1)
        # A:  (D_inner, d_state) -> (1, 1, D_inner, d_state)
        dt_ = dt.unsqueeze(-1)                  # (B, L, D_inner, 1)
        A_ = -torch.exp(self.A_log).unsqueeze(0).unsqueeze(0)  # (1, 1, D_inner, d_state)
        A_bar = torch.exp(dt_ * A_)             # (B, L, D_inner, d_state)

        # Discretize B: B_bar = dt * B
        # B: (B, L, d_state) -> (B, L, 1, d_state)
        B_bar = dt_ * B.unsqueeze(2)            # (B, L, D_inner, d_state)

        # Input contribution: B_bar * x
        # x: (B, L, D_inner) -> (B, L, D_inner, 1)
        x_db = B_bar * x.unsqueeze(-1)          # (B, L, D_inner, d_state)

        # Sequential scan
        h = torch.zeros(batch, d_inner, d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seq_len):
            h = A_bar[:, t] * h + x_db[:, t]    # (B, D_inner, d_state)
            y_t = (h * C[:, t].unsqueeze(1)).sum(-1)  # (B, D_inner)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)  # (B, L, D_inner)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            output: (batch, seq_len, d_model)
        """
        residual = x
        B, L, _ = x.shape

        # Input projection + gate split
        xz = self.in_proj(x)                    # (B, L, 2 * D_inner)
        x_in, z = xz.chunk(2, dim=-1)           # each (B, L, D_inner)

        # Causal conv1d
        x_conv = x_in.transpose(1, 2)           # (B, D_inner, L)
        x_conv = self.conv1d(x_conv)[:, :, :L]  # trim to causal
        x_conv = x_conv.transpose(1, 2)          # (B, L, D_inner)
        x_conv = F.silu(x_conv)

        # Project to SSM parameters
        ssm_params = self.x_proj(x_conv)         # (B, L, 2*d_state + 1)
        B_ssm = ssm_params[..., :self.d_state]
        C_ssm = ssm_params[..., self.d_state:2*self.d_state]
        dt = F.softplus(ssm_params[..., -1])     # (B, L)

        # Expand dt to inner dim
        dt = dt.unsqueeze(-1).expand(-1, -1, self.d_inner)  # (B, L, D_inner)

        # SSM scan
        A = -torch.exp(self.A_log)               # (D_inner, d_state)
        y = self._ssm_scan(x_conv, A, B_ssm, C_ssm, dt)

        # Skip connection with D
        y = y + x_conv * self.D.unsqueeze(0).unsqueeze(0)

        # Gate with z
        y = y * F.silu(z)

        # Output projection
        out = self.out_proj(y)
        out = self.dropout(out)

        return self.norm(out + residual)
