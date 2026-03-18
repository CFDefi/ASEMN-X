"""Layer C — Expert load-balancing loss.

Prevents expert collapse and encourages even utilization across
experts and tiers.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .router import RoutingDecision


def load_balancing_loss(routing: RoutingDecision, num_experts: int) -> torch.Tensor:
    """Compute auxiliary load-balancing loss (Switch Transformer style).

    Encourages each expert to receive roughly equal fraction of tokens.

    Args:
        routing: RoutingDecision from HierarchicalRouter
        num_experts: number of experts per family

    Returns:
        Scalar loss
    """
    # routing_logits: (B, T, num_experts)
    logits = routing.routing_logits
    B, T, E = logits.shape

    # Fraction of tokens routed to each expert (from hard assignments)
    indices = routing.expert_indices  # (B, T, top_k)
    flat_indices = indices.reshape(-1)  # flatten
    counts = torch.zeros(E, device=logits.device)
    counts.scatter_add_(0, flat_indices.long(), torch.ones_like(flat_indices, dtype=torch.float32))
    fraction_routed = counts / (B * T * indices.size(-1))

    # Mean routing probability per expert
    probs = F.softmax(logits, dim=-1)  # (B, T, E)
    mean_probs = probs.mean(dim=(0, 1))  # (E,)

    # Loss: sum(fraction * mean_prob) * num_experts
    loss = (fraction_routed * mean_probs).sum() * E

    return loss
