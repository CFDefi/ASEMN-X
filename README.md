# ASEMN-X

### Adaptive Sparse Expert Memory Network with eXtreme Test-Time Reasoning

> A hierarchical sparse expert architecture with hybrid attention/SSM sequence modeling, latent recurrent reasoning, learned long-term memory, retrieval, and verifier-guided adaptive inference.

---

## Table of Contents

- [Design Philosophy](#design-philosophy)
- [Architecture Overview](#architecture-overview)
- [Layer-by-Layer Breakdown](#layer-by-layer-breakdown)
- [Adaptive Compute Governor](#adaptive-compute-governor)
- [Training System](#training-system)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Dependencies](#dependencies)
- [License](#license)

---

## Design Philosophy

ASEMN-X is built on four foundational principles:

| Principle | Implementation |
|---|---|
| **Dense intelligence when needed** | Latent recurrent reasoning, heavy experts, full propose→critique→revise→verify loops |
| **Sparse compute when possible** | Hierarchical MoE routing, difficulty-aware budgets, lightweight expert variants |
| **Persistent memory across time** | Episodic retrieval + Titans-style neural long-term memory with test-time updates |
| **Dynamic reasoning depth** | Compute governor, ACT-style hidden-state halting, tree/beam search for hard problems |

The core insight: **not every token needs the same compute.** Easy inputs skip the heavy pipeline. Hard inputs get deep recurrence, tree search, verification loops, and world-model planning — all controlled dynamically by the Compute Governor.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          ASEMN-X FORWARD PASS                                │
│                                                                              │
│  ┌─── Stage 1: PERCEPTION ──────────────────────────────────────────────┐    │
│  │  Input IDs → BPE Embedding + RoPE → Domain Detection → Difficulty   │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│  ┌─── Stage 2: GOVERNOR ───────────────────────────────────────────────┐    │
│  │  difficulty + uncertainty → InferenceBudget                         │    │
│  │  (reasoning steps, heavy experts, retrieval, verifier, tree search) │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│  ┌─── Stages 3-4: BACKBONE + MoE ─────────────────────────────────────┐    │
│  │  [Attention → Mamba SSM → SwiGLU FFN] × N macro-blocks              │    │
│  │  Cross-layer residual highways                                      │    │
│  │  3-tier hierarchical routing → Expert enrichment                    │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│  ┌─── Stage 5: MEMORY READ ───────────────────────────────────────────┐    │
│  │  Working Memory (cross-attention)                                   │    │
│  │  Episodic Memory (cosine retrieval + gated injection)               │    │
│  │  Neural LTM (Titans-style cross-attention read)                     │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│  ┌─── Stage 6: LATENT REASONING ──────────────────────────────────────┐    │
│  │  Recurrent Workspace → Iterative Refinement (ACT halting)           │    │
│  │  Optional: Tree/Beam Search (reward-model scored)                   │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│  ┌─── Stage 7: VERIFIER LOOP ─────────────────────────────────────────┐    │
│  │  7a. Propose → Symbolic Check + Reward Score → Revise → Re-verify   │    │
│  │  7b. World-Model Rollout (GRU dynamics, plan scoring)               │    │
│  │  7c. Multi-Candidate Generation + Consistency Check + Reranking     │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│  ┌─── Stage 8: OUTPUT ────────────────────────────────────────────────┐    │
│  │  Speculative Decoder → Confidence Calibration                       │    │
│  │  Answer + Rationale Generation                                      │    │
│  │  Tool/Action Interface (classify action, act gate)                  │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                                    │                                         │
│                                    ▼                                         │
│  ┌─── Stage 9: MEMORY WRITE ──────────────────────────────────────────┐    │
│  │  Compress → Update Episodic Memory (ring buffer)                    │    │
│  │  Surprise-gated Neural LTM Update                                   │    │
│  │  Working Memory FIFO Write                                          │    │
│  └──────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Layer-by-Layer Breakdown

### Layer A: Input & Perception

The perception layer converts raw tokens into dense representations and extracts metadata that governs downstream compute allocation.

| Module | Purpose |
|---|---|
| `ModalityEncoder` | BPE tokenization → embedding with learned scaling → RoPE positional encoding |
| `DomainDetector` | Classifies input into domain families (language, code, math, planning, vision, robotics) via soft probabilities |
| `DifficultyEstimator` | Predicts task difficulty ∈ [0,1] and uncertainty ∈ [0,1] using shared hidden + separate sigmoid heads |
| `CacheLookup` | KV cache manager — stores per-layer key-value pairs for efficient autoregressive inference |

**Key design:** Domain detection feeds directly into Tier-1 expert routing. Difficulty + uncertainty feed the Compute Governor.

---

### Layer B: Hybrid Sequence Backbone

Replaces a pure Transformer with a **hybrid attention/SSM** architecture for the best of both worlds:

```
Macro-Block = [Multi-Head Attention → Selective SSM → SwiGLU FFN]
Backbone = Macro-Block × N + Cross-Layer Residual Highways
```

| Module | Purpose |
|---|---|
| `MultiHeadAttention` | Scaled dot-product attention with RoPE, GQA (grouped-query attention), causal masking, and KV caching |
| `SelectiveSSM` | Mamba-style selective state-space model — input-dependent A/B/C/Δ matrices, causal conv1d, HiPPO initialization. **O(L) complexity** vs attention's O(L²) |
| `HybridMacroBlock` | One attention + one SSM + shared SwiGLU FFN, each with pre-RMSNorm + residual |
| `HybridBackbone` | N stacked macro-blocks with learned cross-layer residual gates |

**Compression utilities:**
- `LowRankProjection` — efficient down/up projection for cheaper cross-layer routing
- `DynamicTokenCompressor` — importance scoring → low-info token merging mid-sequence
- `ResidualStreamManager` — weighted aggregation of all layer outputs

**Why hybrid?** Attention excels at precise token-to-token reasoning. SSMs provide efficient long-sequence modeling with linear complexity. Alternating them captures both strengths.

---

### Layer C: Hierarchical Sparse Expert Fabric

A **3-tier Mixture-of-Experts** system that routes tokens through progressively finer expert selection:

```
Tier 1: Domain Family     (language / code / math / planning / ...)
   ↓
Tier 2: Specialist Expert  (top-k within family, differentiable gating)
   ↓
Tier 3: Variant Selector   (lightweight vs heavy, difficulty-gated)
```

| Module | Purpose |
|---|---|
| `Tier1Router` | Routes to domain family using domain detector logits |
| `Tier2Router` | Top-k differentiable gating within the selected family (with noise for exploration) |
| `Tier3MicroRouter` | Binary lightweight/heavy selection based on difficulty signal |
| `HierarchicalRouter` | Composes all three tiers into one routing decision |
| `ExpertPool` | Manages all expert families — each family has lightweight (0.5× width) and heavy (2× width) SwiGLU variants |
| `load_balancing_loss` | Switch Transformer-style auxiliary loss preventing expert collapse |

**Why hierarchical?** Flat MoE with 100+ experts suffers from routing instability. Hierarchical routing constrains the search space: domain first, specialist second, variant third.

---

### Layer D: Latent Reasoning Core

The reasoning layer enables **deep thinking without long output sequences** by operating in hidden state space:

| Module | Purpose |
|---|---|
| `LatentWorkspace` | Learnable initial state, attention-based read from context, gated write with retain/update control |
| `IterativeRefiner` | Recurrent loop over workspace: each step reads context, updates workspace, checks halting criterion. Budget-aware (governor can cap iterations) |
| `HaltingCriterion` | ACT-style learned predictor — outputs halt probability per sample per step. Training loss encourages early stopping when confident |
| `TreeSearchReasoner` | For hard problems: generates diverse branches via head-specific projections, scores with reward model, prunes to top-k beams |

**Adaptive computation:** Easy inputs halt after 1-2 steps. Hard inputs may run 8+ refinement steps or spawn tree search. The governor decides.

---

### Layer E: Memory System

Three memory systems at different timescales:

| System | Scope | Module | Mechanism |
|---|---|---|---|
| **Working Memory** | Current context | `WorkingMemory` | Cross-attention read from slot buffer, gated FIFO write |
| **Episodic Memory** | Past interactions | `EpisodicMemory` | Cosine-similarity retrieval from ring buffer (capacity: 10K), gated injection into hidden state |
| **Neural LTM** | Learned knowledge | `NeuralLongTermMemory` | Titans-inspired trainable memory matrix. **Updates at test time** via surprise-gated gradient steps. Reads via cross-attention |
| **Compressor** | Storage prep | `SummaryCompressor` | Cross-attention distillation: T tokens → T/ratio summary tokens for memory insertion |

**Key innovation:** Neural LTM updates its weights at test time. When the model encounters surprising information (high prediction error), it permanently incorporates it — enabling genuine knowledge accumulation over the model's lifetime.

---

### Layer F: Verifier & Planner

The model doesn't just generate — it **critiques, revises, and validates** its own output:

#### Propose → Critique → Revise → Verify Loop

```python
for _ in range(max_revisions):
    check = symbolic_checker(hidden)      # constraint evaluation
    reward = reward_model(hidden)         # quality scoring
    if check.passed and reward > 0:
        break                             # accept
    hidden = revision_net(hidden, feedback)  # revise using feedback
```

| Module | Purpose |
|---|---|
| `SymbolicChecker` | Learned rule evaluator — checks N constraints, outputs pass/fail + violation logits + confidence |
| `RewardReasoningModel` | Dual scoring: per-step **process reward** + final **outcome reward**. `rerank()` selects best among candidates |
| `WorldModelHead` | GRU-based latent dynamics predictor. `rollout()` simulates future states. `score_plan()` evaluates action sequences before execution |
| `ConsistencyMonitor` | Pairwise comparison of candidate solutions — measures semantic agreement via cosine similarity |
| `revision_net` | Learned revision: concatenates hidden state with verification feedback, projects back to model dimension |

**Multi-candidate generation:** When budget allows, the model generates N diverse candidates, checks their mutual consistency, and reranks with the reward model.

---

### Layer G: Output System

The final output pipeline with multiple production-grade features:

| Module | Purpose |
|---|---|
| `SpeculativeDecoder` | Lightweight draft head generates candidate tokens quickly. Main verification head checks against full model distribution. Accepted tokens skip full compute |
| `ConfidenceCalibrator` | Learned temperature scaling with input-dependent adjustment. Produces well-calibrated probability estimates |
| `AnswerGenerator` | Main answer projection head + gated rationale stream. Rationale gate decides whether to produce chain-of-thought explanation |
| `ToolActionInterface` | Classifies action type (none/tool_call/code_exec/env_action/retrieval), generates action embedding, and gates execution with learned act/don't-act decision |

---

## Adaptive Compute Governor

The `ComputeGovernor` is the brain of ASEMN-X's efficiency — it dynamically allocates compute based on task difficulty:

```python
signal = 0.7 × difficulty + 0.3 × uncertainty
```

| Difficulty | Reasoning Steps | Heavy Experts | Retrieval | Verifier Loop | Tree Search | Candidates | World Model |
|---|---|---|---|---|---|---|---|
| **Easy** (<0.3) | 1 | ✗ | ✗ | ✗ | ✗ | 1 | ✗ |
| **Medium** (0.3-0.7) | ~4 | ✓ | ✓ | ✗ | ✗ | 1 | ✗ |
| **Hard** (>0.7) | 8 | ✓ | ✓ | ✓ | ✓ | 3 | ✓ |

The `InferenceBudget` dataclass controls every downstream stage:
- `reasoning_steps` — caps iterative refinement
- `use_heavy_experts` — activates 2× width expert variants
- `enable_retrieval` — turns on episodic memory lookup
- `enable_verifier` — activates the full propose→critique→revise→verify loop
- `enable_tree_search` — triggers beam/tree reasoning
- `num_candidates` — how many diverse solutions to generate and rerank
- `enable_world_model` — activates multi-step rollout planning

---

## Training System

### Multi-Task Loss

```
L = L_lm + α·L_balance + β·L_halt + γ·L_reward + δ·L_world
```

| Component | Purpose | Default Weight |
|---|---|---|
| `L_lm` | Standard causal language modeling cross-entropy | 1.0 |
| `L_balance` | Expert load-balancing (Switch Transformer style) — prevents collapse | 0.01 |
| `L_halt` | ACT ponder cost — encourages early halting when confident | 0.01 |
| `L_reward` | Reward model signal — drives quality improvement | 0.1 |
| `L_world` | World model prediction accuracy | 0.05 |

### Trainer Features

| Feature | Details |
|---|---|
| Mixed Precision | AMP via `torch.cuda.amp` (configurable) |
| Gradient Accumulation | Configurable accumulation steps for large effective batch sizes |
| LR Schedule | Linear warmup → cosine decay |
| Logging | Per-step loss breakdown with configurable frequency |

---

## Quick Start

### Basic Forward Pass

```python
import torch
from asemnx import ASEMNXConfig, ASEMNXModel

# Create model from default config
config = ASEMNXConfig.from_yaml("configs/default.yaml")
model = ASEMNXModel(config)

# Inspect parameter distribution
params = model.count_parameters()
for component, count in params.items():
    print(f"  {component}: {count:,} parameters")

# Forward pass
input_ids = torch.randint(0, config.vocab_size, (1, 128))
output = model(input_ids)

print(f"Logits:     {output.logits.shape}")        # (1, 128, 32000)
print(f"Confidence: {output.confidence}")            # model confidence score
print(f"Domains:    {output.domain_probs}")          # domain family probabilities
print(f"Steps:      {output.reasoning_steps}")       # reasoning iterations used
print(f"Revisions:  {output.revision_count}")        # verifier revision count
```

### Training

```python
from asemnx.training import ASEMNXTrainer

trainer = ASEMNXTrainer(model, config, device="cuda")

# Single training step
labels = torch.randint(0, config.vocab_size, (1, 128))
metrics = trainer.train_step(input_ids, labels)
print(metrics)  # {'loss': ..., 'loss_lm': ..., 'loss_balance': ..., ...}

# Full epoch
metrics = trainer.train_epoch(data_iterator, steps_per_epoch=1000)
```

### Autoregressive Generation

```python
prompt = torch.randint(0, config.vocab_size, (1, 32))

generated = model.generate(
    prompt,
    max_new_tokens=128,
    temperature=0.8,
    top_k=50,
)
print(f"Generated {generated.shape[1] - 32} new tokens")
```

### Loading from YAML Config

```python
# All hyperparameters are centralized in YAML
config = ASEMNXConfig.from_yaml("configs/default.yaml")

# Or create programmatically
config = ASEMNXConfig(
    d_model=256,
    vocab_size=16000,
    max_seq_len=1024,
    num_macro_blocks=4,
)
config.reasoning.max_recurrent_steps = 4
config.governor.difficulty_thresholds = [0.25, 0.65]
```

---

## Configuration

All hyperparameters are managed through nested dataclasses with YAML serialization:

```yaml
# configs/default.yaml
model:
  d_model: 512
  vocab_size: 32000
  max_seq_len: 2048
  num_macro_blocks: 6

attention:
  num_heads: 8
  head_dim: 64
  num_kv_heads: 8      # set < num_heads for GQA
  use_rope: true

ssm:
  d_state: 16
  d_conv: 4
  expand_factor: 2

experts:
  num_domain_families: 6
  experts_per_family: 4
  top_k_experts: 2
  lightweight_dim_ratio: 0.5
  heavy_dim_ratio: 2.0

reasoning:
  max_recurrent_steps: 8
  halt_threshold: 0.95
  beam_width: 4
  max_tree_depth: 3

memory:
  working_memory_slots: 512
  episodic_capacity: 10000
  episodic_top_k: 8
  neural_ltm_size: 1024
  neural_ltm_lr: 0.001
  compress_ratio: 4

verifier:
  reward_hidden_dim: 256
  world_model_horizon: 4
  world_model_d_state: 128

governor:
  difficulty_thresholds: [0.3, 0.7]
  min_reasoning_steps: 1
  max_reasoning_steps: 8

training:
  learning_rate: 0.0003
  weight_decay: 0.01
  warmup_steps: 1000
  max_steps: 100000
  grad_accum_steps: 4
  mixed_precision: true
  loss_weights:
    lm: 1.0
    balance: 0.01
    halt: 0.01
    reward: 0.1
    world_model: 0.05
```

---

## Project Structure

```
ASEMN-X/
├── README.md                            # This file
├── pyproject.toml                       # Project metadata and dependencies
├── configs/
│   └── default.yaml                     # Full default configuration
│
├── asemnx/
│   ├── __init__.py                      # Public API: ASEMNXConfig, ASEMNXModel, ASEMNXOutput
│   ├── config.py                        # 10 nested dataclasses + YAML loader
│   ├── model.py                         # Top-level 9-stage pipeline orchestrator
│   │
│   ├── perception/                      # Layer A
│   │   ├── tokenizer.py                 #   ModalityEncoder, RotaryEmbedding
│   │   ├── domain_detector.py           #   DomainDetector (6-family classifier)
│   │   ├── difficulty_estimator.py      #   DifficultyEstimator (difficulty + uncertainty)
│   │   └── cache.py                     #   KVCache, CacheLookup
│   │
│   ├── layers/                          # Layer B
│   │   ├── attention.py                 #   MultiHeadAttention (RoPE, GQA, causal)
│   │   ├── ssm.py                       #   SelectiveSSM (Mamba-style, HiPPO init)
│   │   ├── hybrid_block.py              #   HybridMacroBlock, HybridBackbone
│   │   └── compression.py              #   LowRankProjection, TokenCompressor, ResidualStream
│   │
│   ├── experts/                         # Layer C
│   │   ├── router.py                    #   Tier1/2/3 routers + HierarchicalRouter
│   │   ├── expert_pool.py              #   Expert, ExpertFamily, ExpertPool
│   │   └── balancing.py                #   load_balancing_loss
│   │
│   ├── reasoning/                       # Layer D
│   │   ├── latent_workspace.py          #   LatentWorkspace (read/write/initialize)
│   │   ├── iterative_refiner.py         #   IterativeRefiner, HaltingCriterion
│   │   └── tree_search.py              #   TreeSearchReasoner (beam/tree expansion)
│   │
│   ├── memory/                          # Layer E
│   │   ├── working_memory.py            #   WorkingMemory (cross-attention, FIFO)
│   │   ├── episodic_memory.py           #   EpisodicMemory (cosine retrieval, ring buffer)
│   │   ├── neural_ltm.py               #   NeuralLongTermMemory (Titans-style, test-time updates)
│   │   └── compressor.py               #   SummaryCompressor (cross-attention distillation)
│   │
│   ├── verifier/                        # Layer F
│   │   ├── symbolic_checker.py          #   SymbolicChecker (constraint evaluation)
│   │   ├── reward_model.py              #   RewardReasoningModel (process + outcome scoring)
│   │   ├── world_model.py               #   WorldModelHead (GRU dynamics, rollout, plan scoring)
│   │   └── consistency.py               #   ConsistencyMonitor (pairwise agreement)
│   │
│   ├── output/                          # Layer G
│   │   ├── speculative_decoder.py       #   SpeculativeDecoder (draft + verify)
│   │   ├── calibration.py               #   ConfidenceCalibrator (learned temperature)
│   │   ├── generator.py                 #   AnswerGenerator (answer + gated rationale)
│   │   └── tool_interface.py            #   ToolActionInterface (action classification + gate)
│   │
│   ├── governor/                        # Adaptive Inference
│   │   └── compute_governor.py          #   ComputeGovernor, InferenceBudget
│   │
│   └── training/                        # Training Infrastructure
│       ├── losses.py                    #   Multi-task loss combination
│       └── trainer.py                   #   ASEMNXTrainer (AMP, grad accum, cosine LR)
│
└── tests/                               # 80 tests across 10 files
    ├── test_perception.py               #   9 tests — tokenizer, RoPE, domain, difficulty, cache
    ├── test_layers.py                   #  10 tests — attention, SSM, hybrid blocks, compression
    ├── test_experts.py                  #   7 tests — routing tiers, expert pool, balancing
    ├── test_reasoning.py                #   6 tests — workspace, halting, refiner, budgets
    ├── test_memory.py                   #  10 tests — working, episodic, neural LTM, compressor
    ├── test_verifier.py                 #   7 tests — symbolic checker, reward, world model, consistency
    ├── test_output.py                   #   6 tests — speculative decoder, calibration, generator, tools
    ├── test_governor.py                 #   5 tests — easy/medium/hard budgets, aggregation
    └── test_integration.py              #  16 tests — full pipeline, generation, config, imports
```

---

## Testing

```bash
# Run all 80 tests
python -m pytest tests/ -v

# Run specific layer
python -m pytest tests/test_layers.py -v

# Run integration tests only
python -m pytest tests/test_integration.py -v

# Run with coverage (requires pytest-cov)
python -m pytest tests/ --cov=asemnx --cov-report=term-missing
```

### Test Coverage

| Suite | Tests | Coverage Area |
|---|---|---|
| `test_perception.py` | 9 | Tokenizer shapes, RoPE cache, domain probabilities, difficulty bounds, KV cache ops |
| `test_layers.py` | 10 | Attention output shapes, causal masking, GQA, SSM residuals, hybrid blocks, compression |
| `test_experts.py` | 7 | All three routing tiers, expert forward pass, pool dispatch, balancing loss positivity |
| `test_reasoning.py` | 6 | Workspace init/read/write, halting range, refiner convergence, budget override |
| `test_memory.py` | 10 | Memory init, read/write, insert+retrieve, empty retrieval, LTM surprise, compression ratios |
| `test_verifier.py` | 7 | Checker output shapes, reward scoring bounds, reranking, rollout shapes, consistency |
| `test_output.py` | 6 | Draft/verify, logit shapes, calibration sums-to-1, rationale gating, action interface |
| `test_governor.py` | 5 | Budget profiles (easy/medium/hard), aggregation, field completeness |
| `test_integration.py` | 16 | Full forward, loss, backward, each pipeline stage, generation, param counts, YAML, imports |

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `torch` | ≥ 2.1.0 | Core deep learning framework |
| `einops` | ≥ 0.7.0 | Efficient tensor manipulation |
| `pyyaml` | ≥ 6.0 | Configuration file loading |
| `pytest` | ≥ 7.0 | Testing (dev dependency) |

Install:
```bash
pip install torch einops pyyaml
pip install pytest  # for testing
```

---

## Key References

| Paper / System | What ASEMN-X Borrows |
|---|---|
| **Mamba** (Gu & Dao, 2023) | Selective state-space model design with input-dependent gating |
| **Switch Transformers** (Fedus et al., 2022) | Load-balancing loss for MoE routing stability |
| **Adaptive Computation Time** (Graves, 2016) | Learned halting criterion for dynamic compute depth |
| **Titans** (Meta, 2024) | Neural long-term memory with surprise-gated test-time weight updates |
| **STaR / Self-Taught Reasoner** (Zelikman et al., 2022) | Iterative self-refinement in latent space |
| **Speculative Decoding** (Leviathan et al., 2023) | Draft-and-verify paradigm for faster autoregressive generation |
| **Process Reward Models** (Lightman et al., 2023) | Per-step reasoning quality scoring |

---

## License

Proprietary — © 2026 Ace Van Fossen. All rights reserved.
