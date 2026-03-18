"""Layer G — Speculative decoder.

Drafts tokens with a lightweight head and verifies with the
main model for faster autoregressive generation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpeculativeDecoder(nn.Module):
    """Speculative decoding for faster inference.

    Uses a small draft head to generate candidate tokens quickly,
    then verifies against the full model's distribution.
    """

    def __init__(self, d_model: int, vocab_size: int, draft_len: int = 5):
        super().__init__()
        self.draft_len = draft_len
        self.vocab_size = vocab_size

        # Lightweight draft head (much smaller than main model)
        self.draft_head = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, vocab_size),
        )

        # Main verification head (full capacity)
        self.verify_head = nn.Linear(d_model, vocab_size)

    def draft(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate draft token logits.

        Args:
            hidden: (batch, 1, d_model) — last hidden state

        Returns:
            draft_logits: (batch, vocab_size)
            draft_tokens: (batch,) — argmax tokens
        """
        logits = self.draft_head(hidden.squeeze(1))
        tokens = logits.argmax(dim=-1)
        return logits, tokens

    def verify(
        self,
        hidden: torch.Tensor,
        draft_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Verify draft against main model distribution.

        Args:
            hidden: (batch, seq_len, d_model)
            draft_logits: (batch, seq_len, vocab_size) — draft predictions

        Returns:
            accepted: (batch, seq_len) — bool mask of accepted tokens
            main_logits: (batch, seq_len, vocab_size)
        """
        main_logits = self.verify_head(hidden)
        draft_probs = F.softmax(draft_logits, dim=-1)
        main_probs = F.softmax(main_logits, dim=-1)

        # Acceptance: accept if main_prob >= draft_prob for the drafted token
        draft_tokens = draft_logits.argmax(dim=-1)  # (B, T)
        draft_conf = draft_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)
        main_conf = main_probs.gather(-1, draft_tokens.unsqueeze(-1)).squeeze(-1)

        accepted = main_conf >= draft_conf * 0.8  # slight tolerance

        return accepted, main_logits

    def get_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Get full model logits (non-speculative path).

        Args:
            hidden: (batch, seq_len, d_model)

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        return self.verify_head(hidden)
