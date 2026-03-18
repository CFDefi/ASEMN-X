"""Integration test — full ASEMNXModel forward pass and all pipeline stages."""

import torch
import pytest
from asemnx.config import ASEMNXConfig
from asemnx.model import ASEMNXModel


@pytest.fixture
def small_config():
    """Tiny config for fast testing."""
    cfg = ASEMNXConfig(
        d_model=64,
        vocab_size=256,
        max_seq_len=32,
        num_macro_blocks=2,
        dropout=0.0,
    )
    cfg.attention.num_heads = 4
    cfg.attention.head_dim = 16
    cfg.attention.num_kv_heads = 4
    cfg.ssm.d_state = 4
    cfg.ssm.d_conv = 2
    cfg.ssm.expand_factor = 2
    cfg.experts.num_domain_families = 3
    cfg.experts.experts_per_family = 2
    cfg.experts.top_k_experts = 1
    cfg.reasoning.max_recurrent_steps = 2
    cfg.reasoning.beam_width = 2
    cfg.reasoning.max_tree_depth = 2
    cfg.memory.working_memory_slots = 16
    cfg.memory.episodic_capacity = 64
    cfg.memory.episodic_top_k = 2
    cfg.memory.neural_ltm_size = 16
    cfg.memory.compress_ratio = 2
    cfg.verifier.reward_hidden_dim = 32
    cfg.verifier.world_model_d_state = 16
    cfg.verifier.world_model_horizon = 2
    cfg.governor.max_reasoning_steps = 2
    cfg.governor.difficulty_thresholds = [0.3, 0.7]
    return cfg


class TestForwardPass:
    def test_basic_forward(self, small_config):
        """Full forward pass with random input produces correctly shaped logits."""
        model = ASEMNXModel(small_config)
        input_ids = torch.randint(0, 256, (2, 16))
        output = model(input_ids)
        assert output.logits.shape == (2, 16, 256)
        assert output.confidence is not None
        assert output.domain_probs is not None
        assert output.domain_probs.shape[1] == 3

    def test_forward_with_labels(self, small_config):
        """Forward pass with labels should compute loss."""
        model = ASEMNXModel(small_config)
        input_ids = torch.randint(0, 256, (2, 16))
        labels = torch.randint(0, 256, (2, 16))
        output = model(input_ids, labels)
        assert output.loss is not None
        assert output.loss.dim() == 0  # scalar
        assert output.loss.item() > 0
        assert output.auxiliary_losses is not None
        assert "lm" in output.auxiliary_losses
        assert "balance" in output.auxiliary_losses

    def test_backward_pass(self, small_config):
        """Loss should be backpropable through all components."""
        model = ASEMNXModel(small_config)
        input_ids = torch.randint(0, 256, (2, 16))
        labels = torch.randint(0, 256, (2, 16))
        output = model(input_ids, labels)
        output.loss.backward()
        grad_count = sum(1 for p in model.parameters() if p.grad is not None)
        assert grad_count > 0


class TestPipelineStages:
    def test_backbone_and_experts(self, small_config):
        """Stages 3-4: backbone + expert enrichment produces correct shapes."""
        model = ASEMNXModel(small_config)
        x = torch.randn(2, 16, 64)
        cos, sin = model.encoder.rope(16)
        domain_probs = torch.softmax(torch.randn(2, 3), dim=-1)
        hidden, routing, aux = model._run_backbone_and_experts(x, cos, sin, domain_probs)
        assert hidden.shape == (2, 16, 64)
        assert "balance" in aux

    def test_memory_read(self, small_config):
        """Stage 5: memory read produces correct shapes."""
        from asemnx.governor.compute_governor import InferenceBudget
        model = ASEMNXModel(small_config)
        hidden = torch.randn(2, 16, 64)
        budget = InferenceBudget(2, False, True, False, False, 1, False)
        out = model._run_memory_read(hidden, budget)
        assert out.shape == (2, 16, 64)

    def test_reasoning(self, small_config):
        """Stage 6: reasoning produces refined state and halting info."""
        from asemnx.governor.compute_governor import InferenceBudget
        model = ASEMNXModel(small_config)
        hidden = torch.randn(2, 16, 64)
        context = torch.randn(2, 16, 64)
        budget = InferenceBudget(2, True, True, False, False, 1, False)
        out, aux = model._run_reasoning(hidden, context, budget)
        assert out.shape == (2, 16, 64)
        assert "halt" in aux

    def test_reasoning_with_tree_search(self, small_config):
        """Stage 6 with tree search enabled."""
        from asemnx.governor.compute_governor import InferenceBudget
        model = ASEMNXModel(small_config)
        hidden = torch.randn(2, 16, 64)
        context = torch.randn(2, 16, 64)
        budget = InferenceBudget(2, True, True, True, True, 3, True)
        out, aux = model._run_reasoning(hidden, context, budget)
        assert out.shape == (2, 16, 64)

    def test_verifier_loop(self, small_config):
        """Stage 7: verifier loop produces feedback."""
        from asemnx.governor.compute_governor import InferenceBudget
        model = ASEMNXModel(small_config)
        hidden = torch.randn(2, 16, 64)
        context = torch.randn(2, 16, 64)
        budget = InferenceBudget(3, True, True, True, True, 3, True)
        out, aux, revision_count = model._run_verifier_loop(hidden, context, budget)
        assert out.shape == (2, 16, 64)
        assert "reward" in aux
        assert "_verifier_passed" in aux
        assert revision_count >= 0

    def test_world_model(self, small_config):
        """Stage 7b: world model rollout."""
        from asemnx.governor.compute_governor import InferenceBudget
        model = ASEMNXModel(small_config)
        hidden = torch.randn(2, 16, 64)
        budget = InferenceBudget(2, True, True, True, True, 1, True)
        out, aux = model._run_world_model(hidden, budget)
        assert "world_model" in aux
        assert "_world_model_score" in aux

    def test_multi_candidate(self, small_config):
        """Multi-candidate generation + reranking."""
        from asemnx.governor.compute_governor import InferenceBudget
        model = ASEMNXModel(small_config)
        hidden = torch.randn(2, 16, 64)
        budget = InferenceBudget(2, True, True, True, True, 3, True)
        out, aux = model._run_multi_candidate(hidden, budget)
        assert out.shape == (2, 16, 64)
        assert "_consistency_score" in aux

    def test_output(self, small_config):
        """Stage 8: output generation with speculative decoder + calibration."""
        from asemnx.governor.compute_governor import InferenceBudget
        model = ASEMNXModel(small_config)
        hidden = torch.randn(2, 16, 64)
        budget = InferenceBudget(1, False, False, False, False, 1, False)
        logits, probs, confidence, action_out = model._run_output(hidden, budget)
        assert logits.shape == (2, 16, 256)
        assert probs.shape == (2, 16, 256)
        assert confidence.shape == (2,)
        assert action_out.action_type.shape == (2,)
        assert action_out.should_act.shape == (2,)


class TestGeneration:
    def test_generate(self, small_config):
        """Autoregressive generation produces correct length."""
        model = ASEMNXModel(small_config)
        input_ids = torch.randint(0, 256, (1, 8))
        generated = model.generate(input_ids, max_new_tokens=4, top_k=10)
        assert generated.shape == (1, 12)  # 8 + 4

    def test_generate_temperature(self, small_config):
        """Generation with different temperatures."""
        model = ASEMNXModel(small_config)
        input_ids = torch.randint(0, 256, (1, 8))
        gen_cold = model.generate(input_ids, max_new_tokens=2, temperature=0.1)
        gen_hot = model.generate(input_ids, max_new_tokens=2, temperature=2.0)
        assert gen_cold.shape == (1, 10)
        assert gen_hot.shape == (1, 10)


class TestUtilities:
    def test_count_parameters(self, small_config):
        """Parameter counting returns all components."""
        model = ASEMNXModel(small_config)
        counts = model.count_parameters()
        assert "perception" in counts
        assert "backbone" in counts
        assert "experts" in counts
        assert "reasoning" in counts
        assert "memory" in counts
        assert "verifier" in counts
        assert "output" in counts
        assert "total" in counts
        assert counts["total"] > 0
        assert counts["total"] == sum(p.numel() for p in model.parameters())

    def test_config_from_yaml(self):
        """Config loading from YAML → model → forward pass works end-to-end."""
        import tempfile, yaml, os
        cfg_data = {
            "model": {"d_model": 64, "vocab_size": 128, "max_seq_len": 32, "num_macro_blocks": 1},
            "attention": {"num_heads": 4, "head_dim": 16, "num_kv_heads": 4, "use_rope": True, "use_gqa": False},
            "ssm": {"d_state": 4, "d_conv": 2, "expand_factor": 2},
            "experts": {"num_domain_families": 2, "experts_per_family": 2, "top_k_experts": 1,
                        "lightweight_dim_ratio": 0.5, "heavy_dim_ratio": 2.0, "balance_loss_weight": 0.01},
            "reasoning": {"max_recurrent_steps": 2, "halt_threshold": 0.95, "halt_loss_weight": 0.01,
                          "enable_tree_search": False, "beam_width": 2, "max_tree_depth": 2},
            "memory": {"working_memory_slots": 16, "episodic_capacity": 64, "episodic_top_k": 2,
                       "neural_ltm_size": 16, "neural_ltm_lr": 0.001, "compress_ratio": 2},
            "verifier": {"reward_hidden_dim": 32, "world_model_horizon": 2, "world_model_d_state": 16,
                         "consistency_candidates": 2, "enable_world_model": False},
            "output": {"speculative_draft_len": 2, "calibration_temperature": 1.0, "max_rationale_len": 32},
            "governor": {"difficulty_thresholds": [0.3, 0.7], "min_reasoning_steps": 1,
                         "max_reasoning_steps": 2, "enable_verifier_threshold": 0.5},
            "training": {"learning_rate": 0.001, "weight_decay": 0.01, "warmup_steps": 10,
                         "max_steps": 100, "batch_size": 2, "grad_accum_steps": 1,
                         "mixed_precision": False,
                         "loss_weights": {"lm": 1.0, "balance": 0.01, "halt": 0.01, "reward": 0.1, "world_model": 0.05}},
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(cfg_data, f)
            path = f.name
        try:
            cfg = ASEMNXConfig.from_yaml(path)
            assert cfg.d_model == 64
            model = ASEMNXModel(cfg)
            out = model(torch.randint(0, 128, (1, 8)))
            assert out.logits.shape == (1, 8, 128)
        finally:
            os.unlink(path)

    def test_package_imports(self):
        """Public API imports work correctly."""
        from asemnx import ASEMNXConfig, ASEMNXModel, ASEMNXOutput, __version__
        assert __version__ == "0.1.0"
