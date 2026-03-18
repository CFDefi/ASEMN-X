"""Layer G — Confidence calibration.

Temperature-scaled confidence estimation on output logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConfidenceCalibrator(nn.Module):
    """Calibrates model confidence using learned temperature scaling.

    Produces well-calibrated probability estimates from raw logits.
    """

    def __init__(self, d_model: int, initial_temperature: float = 1.0):
        super().__init__()
        # Learned temperature (log-scale for positivity)
        self.log_temperature = nn.Parameter(
            torch.tensor(initial_temperature).log()
        )

        # Input-dependent temperature adjustment
        self.temp_adj = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Softplus(),
        )

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(
        self, logits: torch.Tensor, hidden: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Calibrate logits with temperature scaling.

        Args:
            logits: (batch, seq_len, vocab_size) or (batch, vocab_size)
            hidden: (batch, seq_len, d_model) — for input-dependent temp

        Returns:
            calibrated_probs: same shape as logits
            confidence: (batch,) — max probability as confidence
        """
        temp = self.temperature

        # Input-dependent adjustment
        if hidden is not None:
            if hidden.dim() == 3:
                adj = self.temp_adj(hidden.mean(dim=1)).squeeze(-1)  # (B,)
            else:
                adj = self.temp_adj(hidden).squeeze(-1)
            # Reshape for broadcasting
            if logits.dim() == 3:
                temp = temp * adj.unsqueeze(1).unsqueeze(2)
            else:
                temp = temp * adj.unsqueeze(1)

        calibrated_logits = logits / temp.clamp(min=0.01)
        calibrated_probs = F.softmax(calibrated_logits, dim=-1)

        # Confidence: max probability across vocab
        if calibrated_probs.dim() == 3:
            confidence = calibrated_probs.max(dim=-1).values.mean(dim=-1)
        else:
            confidence = calibrated_probs.max(dim=-1).values

        return calibrated_probs, confidence
