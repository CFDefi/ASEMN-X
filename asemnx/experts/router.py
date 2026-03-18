"""Layer C — Hierarchical 3-tier router for sparse expert selection.

Tier 1: Domain family router (language, code, math, planning, vision, robotics)
Tier 2: Specialist expert router within selected family (top-k)
Tier 3: Lightweight vs heavy expert micro-router
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Optional


@dataclass
class RoutingDecision:
    """Output of hierarchical routing."""
    domain_probs: torch.Tensor       # (batch, num_domains)
    domain_idx: torch.Tensor         # (batch,) — selected domain
    expert_weights: torch.Tensor     # (batch, seq_len, top_k)
    expert_indices: torch.Tensor     # (batch, seq_len, top_k)
    use_heavy: torch.Tensor          # (batch, seq_len) — bool mask
    routing_logits: torch.Tensor     # raw logits for balancing loss


class Tier1Router(nn.Module):
    """Routes to domain families using domain-detector logits."""

    def __init__(self, d_model: int, num_domains: int = 6):
        super().__init__()
        self.gate = nn.Linear(d_model, num_domains, bias=False)
        self.num_domains = num_domains

    def forward(self, x: torch.Tensor, domain_probs: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model)
            domain_probs: (batch, num_domains) — from domain detector (optional override)

        Returns:
            probs: (batch, num_domains)
            domain_idx: (batch,) — argmax domain
        """
        if domain_probs is not None:
            probs = domain_probs
        else:
            pooled = x.mean(dim=1)
            probs = F.softmax(self.gate(pooled), dim=-1)
        domain_idx = probs.argmax(dim=-1)
        return probs, domain_idx


class Tier2Router(nn.Module):
    """Routes to specialist experts within a domain family (top-k gating)."""

    def __init__(self, d_model: int, num_experts_per_family: int = 4, top_k: int = 2):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts_per_family
        self.gate = nn.Linear(d_model, num_experts_per_family, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            weights: (batch, seq_len, top_k) — normalized expert weights
            indices: (batch, seq_len, top_k) — expert indices
            logits: (batch, seq_len, num_experts) — raw logits
        """
        logits = self.gate(x)  # (B, T, num_experts)
        top_k_logits, indices = logits.topk(self.top_k, dim=-1)
        weights = F.softmax(top_k_logits, dim=-1)
        return weights, indices, logits


class Tier3MicroRouter(nn.Module):
    """Selects lightweight vs heavy expert variant per token."""

    def __init__(self, d_model: int):
        super().__init__()
        self.gate = nn.Linear(d_model, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            use_heavy: (batch, seq_len) — boolean: True means use heavy expert
        """
        score = torch.sigmoid(self.gate(x).squeeze(-1))
        return score > 0.5


class HierarchicalRouter(nn.Module):
    """Composes all three routing tiers."""

    def __init__(
        self,
        d_model: int,
        num_domains: int = 6,
        experts_per_family: int = 4,
        top_k: int = 2,
    ):
        super().__init__()
        self.tier1 = Tier1Router(d_model, num_domains)
        # One Tier2 router per domain family
        self.tier2_routers = nn.ModuleList([
            Tier2Router(d_model, experts_per_family, top_k)
            for _ in range(num_domains)
        ])
        self.tier3 = Tier3MicroRouter(d_model)
        self.num_domains = num_domains

    def forward(
        self, x: torch.Tensor, domain_probs: Optional[torch.Tensor] = None
    ) -> RoutingDecision:
        """
        Args:
            x: (batch, seq_len, d_model)

        Returns:
            RoutingDecision with all routing info
        """
        B, T, D = x.shape

        # Tier 1: pick domain
        d_probs, d_idx = self.tier1(x, domain_probs)

        # Tier 2: for each sample in batch, use the corresponding domain's router
        # For simplicity in batched execution, we run all routers and gather
        all_weights = []
        all_indices = []
        all_logits = []
        for i in range(self.num_domains):
            w, idx, logits = self.tier2_routers[i](x)
            all_weights.append(w)
            all_indices.append(idx)
            all_logits.append(logits)

        # Stack: (num_domains, B, T, top_k) etc.
        stacked_weights = torch.stack(all_weights, dim=0)
        stacked_indices = torch.stack(all_indices, dim=0)
        stacked_logits = torch.stack(all_logits, dim=0)

        # Gather per-sample by domain_idx
        selector = d_idx.view(1, B, 1, 1).expand(-1, -1, T, stacked_weights.size(-1))
        expert_weights = stacked_weights.gather(0, selector).squeeze(0)
        expert_indices = stacked_indices.gather(0, selector).squeeze(0)

        logit_selector = d_idx.view(1, B, 1, 1).expand(-1, -1, T, stacked_logits.size(-1))
        routing_logits = stacked_logits.gather(0, logit_selector).squeeze(0)

        # Tier 3: lightweight vs heavy
        use_heavy = self.tier3(x)

        return RoutingDecision(
            domain_probs=d_probs,
            domain_idx=d_idx,
            expert_weights=expert_weights,
            expert_indices=expert_indices,
            use_heavy=use_heavy,
            routing_logits=routing_logits,
        )
