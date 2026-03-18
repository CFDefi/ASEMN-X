"""Layer G — Tool and action interface.

Structured output formatter for tool calls, code execution,
and environment actions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from enum import Enum


class ActionType(Enum):
    NONE = 0
    TOOL_CALL = 1
    CODE_EXEC = 2
    ENV_ACTION = 3
    RETRIEVAL = 4


@dataclass
class ActionOutput:
    """Structured action output."""
    action_type: torch.Tensor       # (batch,) — ActionType index
    action_embedding: torch.Tensor  # (batch, d_model)
    action_confidence: torch.Tensor # (batch,)
    should_act: torch.Tensor        # (batch,) — bool


class ToolActionInterface(nn.Module):
    """Decides whether the model should take an action (tool call, code
    execution, etc.) and produces structured action embeddings.
    """

    def __init__(self, d_model: int, num_action_types: int = 5):
        super().__init__()
        self.num_action_types = num_action_types

        # Action type classifier
        self.type_classifier = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, num_action_types),
        )

        # Action embedding generator
        self.action_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        # Act/don't-act gate
        self.act_gate = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

    def forward(self, hidden: torch.Tensor) -> ActionOutput:
        """
        Args:
            hidden: (batch, seq_len, d_model)

        Returns:
            ActionOutput with type, embedding, confidence, and act decision
        """
        pooled = hidden.mean(dim=1)  # (B, D)

        # Classify action type
        type_logits = self.type_classifier(pooled)  # (B, num_types)
        type_probs = F.softmax(type_logits, dim=-1)
        action_type = type_logits.argmax(dim=-1)  # (B,)
        confidence = type_probs.max(dim=-1).values  # (B,)

        # Generate action embedding
        action_embedding = self.action_proj(pooled)  # (B, D)

        # Should we act?
        act_score = self.act_gate(pooled).squeeze(-1)  # (B,)
        should_act = act_score > 0.5

        return ActionOutput(
            action_type=action_type,
            action_embedding=action_embedding,
            action_confidence=confidence,
            should_act=should_act,
        )
