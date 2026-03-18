"""Tests for the compute governor."""

import torch
import pytest
from asemnx.perception.difficulty_estimator import DifficultyEstimate
from asemnx.governor.compute_governor import ComputeGovernor, InferenceBudget


class TestComputeGovernor:
    def test_easy_budget(self):
        gov = ComputeGovernor(
            difficulty_thresholds=[0.3, 0.7],
            min_reasoning_steps=1,
            max_reasoning_steps=8,
        )
        estimate = DifficultyEstimate(
            difficulty=torch.tensor([0.1]),
            uncertainty=torch.tensor([0.1]),
        )
        budgets = gov(estimate)
        assert len(budgets) == 1
        b = budgets[0]
        assert b.reasoning_steps == 1
        assert not b.use_heavy_experts
        assert not b.enable_retrieval
        assert not b.enable_verifier
        assert not b.enable_tree_search

    def test_hard_budget(self):
        gov = ComputeGovernor(
            difficulty_thresholds=[0.3, 0.7],
            min_reasoning_steps=1,
            max_reasoning_steps=8,
        )
        estimate = DifficultyEstimate(
            difficulty=torch.tensor([0.9]),
            uncertainty=torch.tensor([0.9]),
        )
        budgets = gov(estimate)
        b = budgets[0]
        assert b.reasoning_steps == 8
        assert b.use_heavy_experts
        assert b.enable_retrieval
        assert b.enable_verifier
        assert b.enable_tree_search
        assert b.num_candidates == 3

    def test_medium_budget(self):
        gov = ComputeGovernor(
            difficulty_thresholds=[0.3, 0.7],
            min_reasoning_steps=1,
            max_reasoning_steps=8,
        )
        estimate = DifficultyEstimate(
            difficulty=torch.tensor([0.5]),
            uncertainty=torch.tensor([0.5]),
        )
        budgets = gov(estimate)
        b = budgets[0]
        assert 1 < b.reasoning_steps < 8
        assert b.use_heavy_experts
        assert not b.enable_verifier

    def test_aggregate(self):
        gov = ComputeGovernor()
        b1 = InferenceBudget(1, False, False, False, False, 1, False)
        b2 = InferenceBudget(8, True, True, True, True, 3, True)
        agg = gov.aggregate_budget([b1, b2])
        assert agg.reasoning_steps == 8
        assert agg.use_heavy_experts
        assert agg.num_candidates == 3

    def test_all_budget_fields(self):
        gov = ComputeGovernor()
        estimate = DifficultyEstimate(
            difficulty=torch.tensor([0.5]),
            uncertainty=torch.tensor([0.5]),
        )
        budgets = gov(estimate)
        b = budgets[0]
        # All fields should be present
        assert hasattr(b, "reasoning_steps")
        assert hasattr(b, "use_heavy_experts")
        assert hasattr(b, "enable_retrieval")
        assert hasattr(b, "enable_verifier")
        assert hasattr(b, "enable_tree_search")
        assert hasattr(b, "num_candidates")
        assert hasattr(b, "enable_world_model")
