"""Tests for Layer F — Verifier and planner."""

import torch
import pytest
from asemnx.verifier.symbolic_checker import SymbolicChecker
from asemnx.verifier.reward_model import RewardReasoningModel
from asemnx.verifier.world_model import WorldModelHead
from asemnx.verifier.consistency import ConsistencyMonitor


class TestSymbolicChecker:
    def test_output(self):
        sc = SymbolicChecker(d_model=64, num_rules=8)
        x = torch.randn(2, 16, 64)
        result = sc(x)
        assert result.passed.shape == (2,)
        assert result.confidence.shape == (2,)
        assert result.violation_logits.shape == (2, 8)


class TestRewardModel:
    def test_scores(self):
        rm = RewardReasoningModel(d_model=64, hidden_dim=32)
        x = torch.randn(2, 16, 64)
        out = rm(x)
        assert out.outcome_score.shape == (2,)
        assert out.process_scores.shape == (2, 16)
        assert out.combined_score.shape == (2,)
        # Scores should be in [-1, 1] (tanh)
        assert (out.outcome_score >= -1).all() and (out.outcome_score <= 1).all()

    def test_rerank(self):
        rm = RewardReasoningModel(d_model=64)
        candidates = [torch.randn(2, 8, 64) for _ in range(3)]
        best_idx, scores = rm.rerank(candidates)
        assert 0 <= best_idx < 3
        assert scores.shape == (3,)


class TestWorldModel:
    def test_rollout(self):
        wm = WorldModelHead(d_model=64, d_state=32, horizon=4)
        state = torch.randn(2, 8, 64)
        result = wm.rollout(state)
        assert result.predicted_states.shape == (2, 4, 64)
        assert result.state_scores.shape == (2, 4)
        assert result.total_score.shape == (2,)

    def test_score_plan(self):
        wm = WorldModelHead(d_model=64, d_state=32, horizon=3)
        state = torch.randn(2, 8, 64)
        plan = torch.randn(2, 3, 64)
        score = wm.score_plan(state, plan)
        assert score.shape == (2,)


class TestConsistencyMonitor:
    def test_single_candidate(self):
        cm = ConsistencyMonitor(d_model=64)
        result = cm([torch.randn(2, 8, 64)])
        assert result.is_consistent.all()

    def test_multiple_candidates(self):
        cm = ConsistencyMonitor(d_model=64)
        candidates = [torch.randn(2, 8, 64) for _ in range(3)]
        result = cm(candidates)
        assert result.consistency_score.shape == (2,)
        assert result.pairwise_scores.shape == (2, 3)  # C(3,2)=3 pairs
