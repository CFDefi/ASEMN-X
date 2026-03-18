"""Tests for Layer A — Perception."""

import torch
import pytest
from asemnx.perception.tokenizer import ModalityEncoder, RotaryEmbedding
from asemnx.perception.domain_detector import DomainDetector
from asemnx.perception.difficulty_estimator import DifficultyEstimator
from asemnx.perception.cache import KVCache, CacheLookup


class TestModalityEncoder:
    def test_output_shape(self):
        enc = ModalityEncoder(vocab_size=1000, d_model=64, max_seq_len=128)
        ids = torch.randint(0, 1000, (2, 32))
        x, cos, sin = enc(ids)
        assert x.shape == (2, 32, 64)
        assert cos.shape[0] == 32
        assert sin.shape[0] == 32

    def test_embedding_scale(self):
        enc = ModalityEncoder(vocab_size=100, d_model=64, max_seq_len=64)
        ids = torch.randint(0, 100, (1, 8))
        x, _, _ = enc(ids)
        # Output should not be all zeros
        assert x.abs().sum() > 0


class TestRotaryEmbedding:
    def test_cache_shape(self):
        rope = RotaryEmbedding(dim=64, max_seq_len=128)
        cos, sin = rope(32)
        assert cos.shape == (32, 64)
        assert sin.shape == (32, 64)


class TestDomainDetector:
    def test_output_probabilities(self):
        det = DomainDetector(d_model=64, num_domains=6)
        x = torch.randn(2, 16, 64)
        probs = det(x)
        assert probs.shape == (2, 6)
        # Should sum to 1 (softmax)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-5)

    def test_all_positive(self):
        det = DomainDetector(d_model=64, num_domains=6)
        probs = det(torch.randn(1, 8, 64))
        assert (probs >= 0).all()


class TestDifficultyEstimator:
    def test_output_range(self):
        est = DifficultyEstimator(d_model=64)
        x = torch.randn(2, 16, 64)
        result = est(x)
        assert result.difficulty.shape == (2,)
        assert result.uncertainty.shape == (2,)
        # Sigmoid output should be in [0, 1]
        assert (result.difficulty >= 0).all() and (result.difficulty <= 1).all()
        assert (result.uncertainty >= 0).all() and (result.uncertainty <= 1).all()


class TestKVCache:
    def test_update_and_get(self):
        cache = KVCache()
        k = torch.randn(1, 4, 8, 16)
        v = torch.randn(1, 4, 8, 16)
        full_k, full_v = cache.update(0, k, v)
        assert full_k.shape == k.shape
        rk, rv = cache.get(0)
        assert rk is not None

    def test_accumulate(self):
        cache = KVCache()
        k1 = torch.randn(1, 4, 4, 16)
        v1 = torch.randn(1, 4, 4, 16)
        cache.update(0, k1, v1)
        k2 = torch.randn(1, 4, 2, 16)
        v2 = torch.randn(1, 4, 2, 16)
        fk, fv = cache.update(0, k2, v2)
        assert fk.shape == (1, 4, 6, 16)

    def test_clear(self):
        cache = KVCache()
        cache.update(0, torch.randn(1, 1, 1, 1), torch.randn(1, 1, 1, 1))
        cache.clear()
        assert cache.max_cached_len == 0
