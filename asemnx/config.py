"""ASEMN-X configuration system — dataclass-based with YAML loading."""

from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class AttentionConfig:
    num_heads: int = 8
    head_dim: int = 64
    use_rope: bool = True
    use_gqa: bool = False
    num_kv_heads: int = 8


@dataclass
class SSMConfig:
    d_state: int = 16
    d_conv: int = 4
    expand_factor: int = 2


@dataclass
class CompressionConfig:
    low_rank_dim: int = 128
    token_merge_ratio: float = 0.0


@dataclass
class ExpertsConfig:
    num_domain_families: int = 6
    experts_per_family: int = 4
    top_k_experts: int = 2
    lightweight_dim_ratio: float = 0.5
    heavy_dim_ratio: float = 2.0
    balance_loss_weight: float = 0.01


@dataclass
class ReasoningConfig:
    max_recurrent_steps: int = 8
    halt_threshold: float = 0.95
    halt_loss_weight: float = 0.01
    enable_tree_search: bool = False
    beam_width: int = 4
    max_tree_depth: int = 3


@dataclass
class MemoryConfig:
    working_memory_slots: int = 512
    episodic_capacity: int = 10000
    episodic_top_k: int = 8
    neural_ltm_size: int = 1024
    neural_ltm_lr: float = 0.001
    compress_ratio: int = 4


@dataclass
class VerifierConfig:
    reward_hidden_dim: int = 256
    world_model_horizon: int = 4
    world_model_d_state: int = 128
    consistency_candidates: int = 3
    enable_world_model: bool = False


@dataclass
class OutputConfig:
    speculative_draft_len: int = 5
    calibration_temperature: float = 1.0
    max_rationale_len: int = 256


@dataclass
class GovernorConfig:
    difficulty_thresholds: List[float] = field(default_factory=lambda: [0.3, 0.7])
    min_reasoning_steps: int = 1
    max_reasoning_steps: int = 8
    enable_verifier_threshold: float = 0.5


@dataclass
class LossWeights:
    lm: float = 1.0
    balance: float = 0.01
    halt: float = 0.01
    reward: float = 0.1
    world_model: float = 0.05


@dataclass
class TrainingConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_steps: int = 100000
    batch_size: int = 8
    grad_accum_steps: int = 4
    mixed_precision: bool = True
    loss_weights: LossWeights = field(default_factory=LossWeights)


@dataclass
class ASEMNXConfig:
    """Master configuration for the entire ASEMN-X model."""

    # Core dimensions
    d_model: int = 512
    vocab_size: int = 32000
    max_seq_len: int = 2048
    num_macro_blocks: int = 6
    dropout: float = 0.1

    # Sub-configs
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    ssm: SSMConfig = field(default_factory=SSMConfig)
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    experts: ExpertsConfig = field(default_factory=ExpertsConfig)
    reasoning: ReasoningConfig = field(default_factory=ReasoningConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    governor: GovernorConfig = field(default_factory=GovernorConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ASEMNXConfig":
        """Load config from a YAML file."""
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        model_cfg = raw.get("model", {})
        cfg = cls(
            d_model=model_cfg.get("d_model", 512),
            vocab_size=model_cfg.get("vocab_size", 32000),
            max_seq_len=model_cfg.get("max_seq_len", 2048),
            num_macro_blocks=model_cfg.get("num_macro_blocks", 6),
            dropout=model_cfg.get("dropout", 0.1),
        )

        # Parse sub-configs
        if "attention" in raw:
            cfg.attention = AttentionConfig(**raw["attention"])
        if "ssm" in raw:
            cfg.ssm = SSMConfig(**raw["ssm"])
        if "compression" in raw:
            cfg.compression = CompressionConfig(**raw["compression"])
        if "experts" in raw:
            cfg.experts = ExpertsConfig(**raw["experts"])
        if "reasoning" in raw:
            cfg.reasoning = ReasoningConfig(**raw["reasoning"])
        if "memory" in raw:
            cfg.memory = MemoryConfig(**raw["memory"])
        if "verifier" in raw:
            cfg.verifier = VerifierConfig(**raw["verifier"])
        if "output" in raw:
            cfg.output = OutputConfig(**raw["output"])
        if "governor" in raw:
            gov = raw["governor"]
            cfg.governor = GovernorConfig(**gov)
        if "training" in raw:
            t = raw["training"]
            lw = t.pop("loss_weights", {})
            cfg.training = TrainingConfig(**t, loss_weights=LossWeights(**lw))

        return cfg
