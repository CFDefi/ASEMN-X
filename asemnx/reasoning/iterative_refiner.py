"""Layer D — Iterative refinement loop with halting.

Runs N recurrent reasoning steps over the workspace. Each step
refines the hidden state by integrating context and expert outputs.
ACT-style halting criterion decides when to stop early.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass

from .latent_workspace import LatentWorkspace


@dataclass
class RefinementOutput:
    """Output of the iterative refinement loop."""
    refined_state: torch.Tensor     # (batch, seq_len, d_model)
    workspace: torch.Tensor         # (batch, num_slots, d_model)
    num_steps_taken: torch.Tensor   # (batch,) — actual steps per sample
    halt_remainders: torch.Tensor   # (batch,) — for ACT loss
    halting_probs: list[torch.Tensor]  # per-step halting probabilities


class HaltingCriterion(nn.Module):
    """Learned predictor that decides when refinement is sufficient (ACT-style)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.halt_predictor = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Predict halt probability.

        Args:
            state: (batch, seq_len, d_model) or (batch, d_model)

        Returns:
            halt_prob: (batch,) — probability of halting
        """
        if state.dim() == 3:
            state = state.mean(dim=1)
        return self.halt_predictor(state).squeeze(-1)


class RefinementStep(nn.Module):
    """One step of iterative refinement.

    Combines current state with workspace read and context.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.state_proj = nn.Linear(d_model * 3, d_model)
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        state: torch.Tensor,
        workspace_read: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            state: (batch, seq_len, d_model) — current reasoning state
            workspace_read: (batch, seq_len, d_model) — from workspace
            context: (batch, seq_len, d_model) — backbone hidden states

        Returns:
            new_state: (batch, seq_len, d_model)
        """
        combined = torch.cat([state, workspace_read, context], dim=-1)
        update = self.state_proj(combined)
        gate = self.gate(state)
        new_state = gate * state + (1 - gate) * update
        return self.norm(new_state)


class IterativeRefiner(nn.Module):
    """Runs recurrent reasoning steps with adaptive halting.

    At each step:
        1. Read from workspace
        2. Refine state
        3. Write back to workspace
        4. Check halting criterion
    """

    def __init__(
        self,
        d_model: int,
        max_steps: int = 8,
        halt_threshold: float = 0.95,
        num_workspace_slots: int = 32,
    ):
        super().__init__()
        self.max_steps = max_steps
        self.halt_threshold = halt_threshold
        self.workspace = LatentWorkspace(d_model, num_workspace_slots)
        self.step = RefinementStep(d_model)
        self.halting = HaltingCriterion(d_model)

        # Workspace write projection (from seq_len to num_slots)
        self.to_workspace = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        budget_steps: int | None = None,
    ) -> RefinementOutput:
        """
        Args:
            x: (batch, seq_len, d_model) — initial reasoning state
            context: (batch, seq_len, d_model) — backbone hidden states
            budget_steps: override max steps (from compute governor)
        """
        B, T, D = x.shape
        max_s = budget_steps or self.max_steps
        device = x.device

        ws = self.workspace.initialize(B, device)
        state = x
        cumulative_halt = torch.zeros(B, device=device)
        steps_taken = torch.zeros(B, device=device)
        active = torch.ones(B, dtype=torch.bool, device=device)
        halting_probs = []

        # Accumulator for weighted output
        accumulated = torch.zeros_like(x)

        for step_idx in range(max_s):
            if not active.any():
                break

            # Read from workspace
            ws_read = self.workspace.read(ws, state)

            # Refine
            state = self.step(state, ws_read, context)

            # Halting probability
            p_halt = self.halting(state)  # (B,)
            halting_probs.append(p_halt)

            # ACT: accumulate halting probability
            still_running = active.float()
            new_halted = (cumulative_halt + p_halt >= self.halt_threshold) & active

            # Remainder for newly halted samples
            remainder = 1.0 - cumulative_halt
            # Weight: for still-running, use p_halt; for newly halted, use remainder
            weight = torch.where(new_halted, remainder, p_halt) * still_running

            accumulated = accumulated + weight.view(B, 1, 1) * state
            cumulative_halt = cumulative_halt + p_halt * still_running
            steps_taken = steps_taken + still_running

            active = active & ~new_halted

            # Write back to workspace (average pool state to workspace slots)
            ws_update = self.to_workspace(state)
            # Pool to workspace size using adaptive avg pool
            ws_update_pooled = torch.nn.functional.adaptive_avg_pool1d(
                ws_update.transpose(1, 2), ws.size(1)
            ).transpose(1, 2)
            ws = self.workspace.write(ws, ws_update_pooled)

        # For any samples still running after max steps, add remainder
        if active.any():
            remainder = (1.0 - cumulative_halt) * active.float()
            accumulated = accumulated + remainder.view(B, 1, 1) * state

        halt_remainders = 1.0 - cumulative_halt

        return RefinementOutput(
            refined_state=accumulated,
            workspace=ws,
            num_steps_taken=steps_taken,
            halt_remainders=halt_remainders,
            halting_probs=halting_probs,
        )
