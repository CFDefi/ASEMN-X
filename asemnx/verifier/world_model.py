"""Layer F — World-model rollout head.

Latent dynamics predictor that simulates future states for planning.
Predicts consequences of actions and scores plans before execution.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class RolloutResult:
    """Result of a world-model rollout."""
    predicted_states: torch.Tensor   # (batch, horizon, d_model)
    state_scores: torch.Tensor       # (batch, horizon) — quality of each predicted state
    total_score: torch.Tensor        # (batch,) — aggregated rollout score


class WorldModelHead(nn.Module):
    """Latent world-model for planning.

    Predicts future states from current state + proposed actions,
    enabling the model to simulate and score plans before execution.

    This supports:
        - "What happens if I do X?"
        - "Optimize this process"
        - "Plan N moves ahead"
        - Control / robotics applications
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 128,
        horizon: int = 4,
    ):
        super().__init__()
        self.horizon = horizon
        self.d_state = d_state

        # State encoder
        self.state_encoder = nn.Sequential(
            nn.Linear(d_model, d_state),
            nn.GELU(),
            nn.LayerNorm(d_state),
        )

        # Dynamics model: state × action → next_state
        self.dynamics = nn.GRUCell(d_state, d_state)

        # Action encoder
        self.action_encoder = nn.Linear(d_model, d_state)

        # State decoder (back to d_model)
        self.state_decoder = nn.Linear(d_state, d_model)

        # State evaluator
        self.state_scorer = nn.Sequential(
            nn.Linear(d_state, d_state // 2),
            nn.GELU(),
            nn.Linear(d_state // 2, 1),
        )

    def rollout(
        self,
        state: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> RolloutResult:
        """Simulate future states.

        Args:
            state: (batch, seq_len, d_model) — current state
            actions: (batch, horizon, d_model) — proposed actions
                     If None, the model self-generates actions

        Returns:
            RolloutResult with predicted states and scores
        """
        B = state.size(0)
        device = state.device

        # Encode initial state
        h = self.state_encoder(state.mean(dim=1))  # (B, d_state)

        predicted_states = []
        state_scores = []

        for t in range(self.horizon):
            # Action input
            if actions is not None and t < actions.size(1):
                a = self.action_encoder(actions[:, t])
            else:
                a = torch.zeros(B, self.d_state, device=device)

            # Step dynamics
            h = self.dynamics(a, h)

            # Decode and score
            decoded = self.state_decoder(h)
            score = self.state_scorer(h).squeeze(-1)

            predicted_states.append(decoded)
            state_scores.append(score)

        predicted = torch.stack(predicted_states, dim=1)  # (B, H, D)
        scores = torch.stack(state_scores, dim=1)          # (B, H)
        total = scores.sum(dim=1)                           # (B,)

        return RolloutResult(
            predicted_states=predicted,
            state_scores=scores,
            total_score=total,
        )

    def score_plan(
        self,
        state: torch.Tensor,
        plan: torch.Tensor,
    ) -> torch.Tensor:
        """Score a proposed plan.

        Args:
            state: (batch, seq_len, d_model)
            plan: (batch, plan_steps, d_model)

        Returns:
            score: (batch,) — plan quality score
        """
        result = self.rollout(state, plan)
        return result.total_score
