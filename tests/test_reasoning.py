"""Tests for Layer D — Latent reasoning core."""

import torch
import pytest
from asemnx.reasoning.latent_workspace import LatentWorkspace
from asemnx.reasoning.iterative_refiner import IterativeRefiner, HaltingCriterion


class TestLatentWorkspace:
    def test_initialize(self):
        ws = LatentWorkspace(d_model=64, num_slots=16)
        state = ws.initialize(2, torch.device("cpu"))
        assert state.shape == (2, 16, 64)

    def test_read(self):
        ws = LatentWorkspace(d_model=64, num_slots=16)
        state = ws.initialize(2, torch.device("cpu"))
        query = torch.randn(2, 8, 64)
        out = ws.read(state, query)
        assert out.shape == (2, 8, 64)

    def test_write(self):
        ws = LatentWorkspace(d_model=64, num_slots=16)
        state = ws.initialize(2, torch.device("cpu"))
        update = torch.randn(2, 16, 64)
        new_state = ws.write(state, update)
        assert new_state.shape == (2, 16, 64)
        assert not torch.allclose(state, new_state)


class TestHaltingCriterion:
    def test_output_range(self):
        h = HaltingCriterion(d_model=64)
        x = torch.randn(2, 8, 64)
        p = h(x)
        assert p.shape == (2,)
        assert (p >= 0).all() and (p <= 1).all()


class TestIterativeRefiner:
    def test_refines(self):
        refiner = IterativeRefiner(
            d_model=64, max_steps=3, halt_threshold=0.95, num_workspace_slots=8,
        )
        x = torch.randn(2, 8, 64)
        ctx = torch.randn(2, 8, 64)
        out = refiner(x, ctx)
        assert out.refined_state.shape == (2, 8, 64)
        assert out.workspace.shape == (2, 8, 64)
        assert out.num_steps_taken.shape == (2,)

    def test_budget_override(self):
        refiner = IterativeRefiner(d_model=64, max_steps=10, num_workspace_slots=8)
        x = torch.randn(1, 4, 64)
        out = refiner(x, x, budget_steps=2)
        # Should take at most 2 steps
        assert out.num_steps_taken.max().item() <= 2
