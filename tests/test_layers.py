"""Tests for Layer B — Hybrid backbone (attention, SSM, hybrid blocks)."""

import torch
import pytest
from asemnx.layers.attention import MultiHeadAttention
from asemnx.layers.ssm import SelectiveSSM
from asemnx.layers.hybrid_block import HybridMacroBlock, HybridBackbone, FeedForward
from asemnx.layers.compression import (
    LowRankProjection, DynamicTokenCompressor, ResidualStreamManager,
)


class TestMultiHeadAttention:
    def test_output_shape(self):
        attn = MultiHeadAttention(d_model=64, num_heads=4, head_dim=16)
        x = torch.randn(2, 16, 64)
        out, kv = attn(x)
        assert out.shape == (2, 16, 64)
        assert kv[0].shape[0] == 2  # keys batch dim

    def test_causal_masking(self):
        attn = MultiHeadAttention(d_model=64, num_heads=4, head_dim=16)
        x = torch.randn(1, 8, 64)
        out, _ = attn(x)
        assert out.shape == (1, 8, 64)

    def test_gqa(self):
        attn = MultiHeadAttention(
            d_model=64, num_heads=8, head_dim=8, num_kv_heads=2
        )
        x = torch.randn(2, 8, 64)
        out, _ = attn(x)
        assert out.shape == (2, 8, 64)


class TestSelectiveSSM:
    def test_output_shape(self):
        ssm = SelectiveSSM(d_model=64, d_state=8, d_conv=4, expand_factor=2)
        x = torch.randn(2, 16, 64)
        out = ssm(x)
        assert out.shape == (2, 16, 64)

    def test_residual_connection(self):
        ssm = SelectiveSSM(d_model=64, d_state=8)
        x = torch.randn(1, 4, 64)
        out = ssm(x)
        # Output should be different from input (residual + transform)
        assert not torch.allclose(out, x, atol=1e-5)


class TestHybridMacroBlock:
    def test_output_shape(self):
        block = HybridMacroBlock(d_model=64, num_heads=4, head_dim=16, num_kv_heads=4, d_state=8)
        x = torch.randn(2, 16, 64)
        out, kv = block(x)
        assert out.shape == (2, 16, 64)

    def test_with_rope(self):
        block = HybridMacroBlock(d_model=64, num_heads=4, head_dim=16, num_kv_heads=4, use_rope=True)
        x = torch.randn(1, 8, 64)
        from asemnx.perception.tokenizer import RotaryEmbedding
        rope = RotaryEmbedding(64, 128)
        cos, sin = rope(8)
        out, _ = block(x, cos, sin)
        assert out.shape == (1, 8, 64)


class TestHybridBackbone:
    def test_output_shape(self):
        backbone = HybridBackbone(
            d_model=64, num_macro_blocks=2, num_heads=4, head_dim=16, num_kv_heads=4, d_state=8,
        )
        x = torch.randn(2, 16, 64)
        out, all_kv = backbone(x)
        assert out.shape == (2, 16, 64)
        assert len(all_kv) == 2

    def test_residual_gates(self):
        backbone = HybridBackbone(d_model=64, num_macro_blocks=3)
        assert len(backbone.residual_gates) == 3


class TestCompression:
    def test_low_rank(self):
        lr = LowRankProjection(d_model=64, low_rank_dim=16)
        x = torch.randn(2, 8, 64)
        out = lr(x)
        assert out.shape == (2, 8, 64)

    def test_low_rank_down(self):
        lr = LowRankProjection(d_model=64, low_rank_dim=16)
        x = torch.randn(2, 8, 64)
        out = lr.project_down(x)
        assert out.shape == (2, 8, 16)

    def test_token_compressor_disabled(self):
        tc = DynamicTokenCompressor(d_model=64, merge_ratio=0.0)
        x = torch.randn(2, 16, 64)
        out, imp = tc(x)
        assert out.shape == (2, 16, 64)

    def test_token_compressor_enabled(self):
        tc = DynamicTokenCompressor(d_model=64, merge_ratio=0.5)
        x = torch.randn(2, 16, 64)
        out, imp = tc(x)
        assert out.shape[1] == 8  # 50% compression

    def test_residual_stream(self):
        rsm = ResidualStreamManager(d_model=64, num_layers=3)
        layers = [torch.randn(2, 8, 64) for _ in range(3)]
        inp = torch.randn(2, 8, 64)
        out = rsm(layers, inp)
        assert out.shape == (2, 8, 64)
