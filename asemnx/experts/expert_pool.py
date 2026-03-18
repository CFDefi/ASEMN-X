"""Layer C — Expert pool and expert modules.

Configurable expert FFN modules with lightweight/heavy variants,
organized into domain families.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .router import RoutingDecision


class Expert(nn.Module):
    """Single expert FFN with SwiGLU activation."""

    def __init__(self, d_model: int, d_expert: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_expert, bias=False)
        self.w2 = nn.Linear(d_expert, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_expert, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ExpertFamily(nn.Module):
    """Collection of experts for one domain, with lightweight and heavy variants."""

    def __init__(
        self,
        d_model: int,
        num_experts: int = 4,
        lightweight_ratio: float = 0.5,
        heavy_ratio: float = 2.0,
    ):
        super().__init__()
        d_light = int(d_model * lightweight_ratio)
        d_heavy = int(d_model * heavy_ratio)

        self.light_experts = nn.ModuleList([
            Expert(d_model, d_light) for _ in range(num_experts)
        ])
        self.heavy_experts = nn.ModuleList([
            Expert(d_model, d_heavy) for _ in range(num_experts)
        ])
        self.num_experts = num_experts

    def forward(
        self,
        x: torch.Tensor,
        expert_indices: torch.Tensor,
        expert_weights: torch.Tensor,
        use_heavy: torch.Tensor,
    ) -> torch.Tensor:
        """Apply selected experts with weighted combination.

        Args:
            x: (batch, seq_len, d_model)
            expert_indices: (batch, seq_len, top_k)
            expert_weights: (batch, seq_len, top_k)
            use_heavy: (batch, seq_len) — bool
        """
        B, T, D = x.shape
        top_k = expert_indices.size(-1)
        output = torch.zeros_like(x)

        for k in range(top_k):
            idx = expert_indices[:, :, k]      # (B, T)
            w = expert_weights[:, :, k:k+1]    # (B, T, 1)

            # Process each expert index
            for e_idx in range(self.num_experts):
                mask = (idx == e_idx)  # (B, T)
                if not mask.any():
                    continue

                tokens = x[mask]  # (N, D)
                heavy_mask = use_heavy[mask]  # (N,)

                # Split into light and heavy
                result = torch.zeros_like(tokens)

                if (~heavy_mask).any():
                    light_tokens = tokens[~heavy_mask]
                    result[~heavy_mask] = self.light_experts[e_idx](light_tokens)

                if heavy_mask.any():
                    heavy_tokens = tokens[heavy_mask]
                    result[heavy_mask] = self.heavy_experts[e_idx](heavy_tokens)

                # Scatter back with weight
                full_result = torch.zeros_like(x)
                full_result[mask] = result
                output = output + full_result * w

        return output


class ExpertPool(nn.Module):
    """Manages all domain expert families and dispatches based on routing."""

    def __init__(
        self,
        d_model: int,
        num_domain_families: int = 6,
        experts_per_family: int = 4,
        lightweight_ratio: float = 0.5,
        heavy_ratio: float = 2.0,
    ):
        super().__init__()
        self.families = nn.ModuleList([
            ExpertFamily(d_model, experts_per_family, lightweight_ratio, heavy_ratio)
            for _ in range(num_domain_families)
        ])
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        routing: RoutingDecision,
    ) -> torch.Tensor:
        """Dispatch to the appropriate domain family's experts.

        Args:
            x: (batch, seq_len, d_model)
            routing: RoutingDecision from HierarchicalRouter
        """
        B, T, D = x.shape
        output = torch.zeros_like(x)

        # Each sample goes to its domain family
        for b in range(B):
            domain = routing.domain_idx[b].item()
            family = self.families[domain]
            sample_out = family(
                x[b:b+1],
                routing.expert_indices[b:b+1],
                routing.expert_weights[b:b+1],
                routing.use_heavy[b:b+1],
            )
            output[b:b+1] = sample_out

        return self.output_norm(x + output)
