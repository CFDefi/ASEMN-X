"""Layer G — Answer and rationale generator.

Final projection head that produces answer tokens and an optional
rationale / chain-of-thought stream.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class GenerationOutput:
    """Output of the answer generator."""
    logits: torch.Tensor          # (batch, seq_len, vocab_size)
    rationale_logits: torch.Tensor | None  # (batch, rationale_len, vocab_size)


class AnswerGenerator(nn.Module):
    """Produces answer logits and optional rationale tokens.

    The rationale head generates an explanatory chain-of-thought
    alongside the main answer.
    """

    def __init__(
        self,
        d_model: int,
        vocab_size: int,
        max_rationale_len: int = 256,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_rationale_len = max_rationale_len

        # Main answer head
        self.answer_head = nn.Linear(d_model, vocab_size, bias=False)

        # Rationale head (separate projection)
        self.rationale_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, vocab_size, bias=False),
        )

        # Rationale gate: should we produce rationale?
        self.rationale_gate = nn.Sequential(
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        generate_rationale: bool = False,
    ) -> GenerationOutput:
        """
        Args:
            hidden: (batch, seq_len, d_model)
            generate_rationale: whether to produce rationale logits

        Returns:
            GenerationOutput with answer and optional rationale logits
        """
        logits = self.answer_head(hidden)

        rationale_logits = None
        if generate_rationale:
            # Use the hidden states to generate rationale
            gate_score = self.rationale_gate(hidden.mean(dim=1))  # (B, 1)
            if gate_score.mean() > 0.3:  # threshold for generating rationale
                rationale_logits = self.rationale_head(hidden)

        return GenerationOutput(
            logits=logits,
            rationale_logits=rationale_logits,
        )
