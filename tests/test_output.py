"""Tests for Layer G — Output system."""

import torch
import pytest
from asemnx.output.speculative_decoder import SpeculativeDecoder
from asemnx.output.calibration import ConfidenceCalibrator
from asemnx.output.generator import AnswerGenerator
from asemnx.output.tool_interface import ToolActionInterface


class TestSpeculativeDecoder:
    def test_draft(self):
        sd = SpeculativeDecoder(d_model=64, vocab_size=100, draft_len=5)
        hidden = torch.randn(2, 1, 64)
        logits, tokens = sd.draft(hidden)
        assert logits.shape == (2, 100)
        assert tokens.shape == (2,)

    def test_get_logits(self):
        sd = SpeculativeDecoder(d_model=64, vocab_size=100)
        hidden = torch.randn(2, 8, 64)
        logits = sd.get_logits(hidden)
        assert logits.shape == (2, 8, 100)


class TestConfidenceCalibrator:
    def test_calibrate(self):
        cal = ConfidenceCalibrator(d_model=64)
        logits = torch.randn(2, 8, 100)
        hidden = torch.randn(2, 8, 64)
        probs, conf = cal(logits, hidden)
        assert probs.shape == (2, 8, 100)
        assert conf.shape == (2,)
        # Probabilities should sum to 1
        assert torch.allclose(probs.sum(dim=-1), torch.ones(2, 8), atol=1e-5)


class TestAnswerGenerator:
    def test_generate(self):
        gen = AnswerGenerator(d_model=64, vocab_size=100)
        hidden = torch.randn(2, 8, 64)
        out = gen(hidden)
        assert out.logits.shape == (2, 8, 100)
        assert out.rationale_logits is None

    def test_with_rationale(self):
        gen = AnswerGenerator(d_model=64, vocab_size=100)
        hidden = torch.randn(2, 8, 64)
        out = gen(hidden, generate_rationale=True)
        assert out.logits.shape == (2, 8, 100)
        # Rationale may or may not be generated depending on gate


class TestToolInterface:
    def test_output(self):
        ti = ToolActionInterface(d_model=64)
        hidden = torch.randn(2, 8, 64)
        out = ti(hidden)
        assert out.action_type.shape == (2,)
        assert out.action_embedding.shape == (2, 64)
        assert out.action_confidence.shape == (2,)
        assert out.should_act.shape == (2,)
