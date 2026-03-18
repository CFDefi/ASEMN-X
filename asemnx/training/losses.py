"""Training losses — combined multi-task loss for ASEMN-X.

L = L_lm + α·L_balance + β·L_halt + γ·L_reward + δ·L_world
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass

from ..config import LossWeights


@dataclass
class LossBreakdown:
    """Detailed loss breakdown for logging."""
    total: torch.Tensor
    lm: torch.Tensor
    balance: torch.Tensor
    halt: torch.Tensor
    reward: torch.Tensor
    world_model: torch.Tensor


def compute_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    vocab_size: int,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Standard causal language modeling loss.

    Args:
        logits: (batch, seq_len, vocab_size)
        labels: (batch, seq_len)
    """
    shift_logits = logits[:, :-1].contiguous().view(-1, vocab_size)
    shift_labels = labels[:, 1:].contiguous().view(-1)
    return F.cross_entropy(shift_logits, shift_labels, ignore_index=ignore_index)


def compute_halt_loss(halt_remainders: torch.Tensor) -> torch.Tensor:
    """ACT ponder cost — encourages early halting.

    Args:
        halt_remainders: (batch,) — 1 - cumulative_halt
    """
    return halt_remainders.mean()


def combine_losses(
    aux_losses: dict[str, torch.Tensor],
    weights: LossWeights,
) -> LossBreakdown:
    """Combine all auxiliary losses with configured weights.

    Args:
        aux_losses: dict of named loss tensors
        weights: LossWeights config

    Returns:
        LossBreakdown with total and individual components
    """
    zero = torch.tensor(0.0, device=next(iter(aux_losses.values())).device)

    lm = aux_losses.get("lm", zero)
    balance = aux_losses.get("balance", zero)
    halt = aux_losses.get("halt", zero)
    reward = aux_losses.get("reward", zero)
    world = aux_losses.get("world_model", zero)

    total = (
        weights.lm * lm
        + weights.balance * balance
        + weights.halt * halt
        + weights.reward * reward
        + weights.world_model * world
    )

    return LossBreakdown(
        total=total,
        lm=lm,
        balance=balance,
        halt=halt,
        reward=reward,
        world_model=world,
    )
