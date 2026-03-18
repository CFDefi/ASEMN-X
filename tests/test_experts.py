"""Tests for Layer C — Hierarchical expert routing."""

import torch
import pytest
from asemnx.experts.router import (
    Tier1Router, Tier2Router, Tier3MicroRouter, HierarchicalRouter,
)
from asemnx.experts.expert_pool import Expert, ExpertFamily, ExpertPool
from asemnx.experts.balancing import load_balancing_loss


class TestRouters:
    def test_tier1(self):
        r = Tier1Router(d_model=64, num_domains=6)
        x = torch.randn(2, 8, 64)
        probs, idx = r(x)
        assert probs.shape == (2, 6)
        assert idx.shape == (2,)

    def test_tier2(self):
        r = Tier2Router(d_model=64, num_experts_per_family=4, top_k=2)
        x = torch.randn(2, 8, 64)
        w, idx, logits = r(x)
        assert w.shape == (2, 8, 2)
        assert idx.shape == (2, 8, 2)
        assert logits.shape == (2, 8, 4)

    def test_tier3(self):
        r = Tier3MicroRouter(d_model=64)
        x = torch.randn(2, 8, 64)
        mask = r(x)
        assert mask.shape == (2, 8)
        assert mask.dtype == torch.bool

    def test_hierarchical(self):
        hr = HierarchicalRouter(d_model=64, num_domains=4, experts_per_family=3, top_k=2)
        x = torch.randn(2, 8, 64)
        rd = hr(x)
        assert rd.domain_probs.shape == (2, 4)
        assert rd.expert_weights.shape == (2, 8, 2)
        assert rd.expert_indices.shape == (2, 8, 2)
        assert rd.use_heavy.shape == (2, 8)


class TestExperts:
    def test_single_expert(self):
        e = Expert(d_model=64, d_expert=128)
        x = torch.randn(4, 64)
        out = e(x)
        assert out.shape == (4, 64)

    def test_expert_pool_forward(self):
        pool = ExpertPool(d_model=64, num_domain_families=4, experts_per_family=3)
        hr = HierarchicalRouter(d_model=64, num_domains=4, experts_per_family=3, top_k=2)
        x = torch.randn(2, 8, 64)
        routing = hr(x)
        out = pool(x, routing)
        assert out.shape == (2, 8, 64)


class TestBalancing:
    def test_loss_positive(self):
        hr = HierarchicalRouter(d_model=64, num_domains=4, experts_per_family=3, top_k=2)
        x = torch.randn(2, 8, 64)
        routing = hr(x)
        loss = load_balancing_loss(routing, 3)
        assert loss.item() > 0
