"""ASEMN-X Full Pipeline Proof — validates the ENTIRE research+production stack.

This goes beyond the module-level proof_of_completeness.py and tests:
  1. Data pipeline — tokenizer, dataset, curriculum sampler, dataloader
  2. Training loop — real trainer with checkpointing and logging
  3. Checkpoint — save, load, resume, verify state restoration
  4. Evaluation — benchmark runner (synthetic) proves the harness works
  5. Profiling — throughput and parameter breakdown
  6. Quantization — INT8, accuracy comparison
  7. Inference engine — single, batch, and streaming generation
  8. Monitoring — runtime metrics collection and snapshots
  9. Failure analysis — inject failures and verify detection
  10. Reliability — LTM reset, health checks, graceful degradation
"""

import sys
import os
import time
import shutil
import json

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, ".")

import torch
import torch.nn as nn

PASS = "[PASS]"
FAIL = "[FAIL]"
results = []


def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    results.append((name, condition, detail))
    print(f"  {status} {name}" + (f" -- {detail}" if detail else ""))
    return condition


def section(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


# ═══════════════════════════════════════════════════════════════
# SETUP — build a small model for testing
# ═══════════════════════════════════════════════════════════════
from asemnx.config import ASEMNXConfig
from asemnx.model import ASEMNXModel

cfg = ASEMNXConfig(d_model=64, vocab_size=256, max_seq_len=32, num_macro_blocks=2, dropout=0.0)
cfg.attention.num_heads = 4; cfg.attention.head_dim = 16; cfg.attention.num_kv_heads = 4
cfg.ssm.d_state = 4; cfg.ssm.d_conv = 2; cfg.ssm.expand_factor = 2
cfg.experts.num_domain_families = 3; cfg.experts.experts_per_family = 2; cfg.experts.top_k_experts = 1
cfg.reasoning.max_recurrent_steps = 2; cfg.reasoning.beam_width = 2; cfg.reasoning.max_tree_depth = 2
cfg.memory.working_memory_slots = 16; cfg.memory.episodic_capacity = 64; cfg.memory.episodic_top_k = 2
cfg.memory.neural_ltm_size = 16; cfg.memory.compress_ratio = 2
cfg.verifier.reward_hidden_dim = 32; cfg.verifier.world_model_d_state = 16; cfg.verifier.world_model_horizon = 2
cfg.governor.max_reasoning_steps = 2; cfg.governor.difficulty_thresholds = [0.3, 0.7]
cfg.training.max_steps = 50; cfg.training.warmup_steps = 5; cfg.training.batch_size = 4
cfg.training.grad_accum_steps = 1; cfg.training.mixed_precision = False

model = ASEMNXModel(cfg)
total_params = sum(p.numel() for p in model.parameters())
print(f"\nModel: {total_params:,} params on CPU\n")

# ═══════════════════════════════════════════════════════════════
# 1. DATA PIPELINE
# ═══════════════════════════════════════════════════════════════
section("1. DATA PIPELINE — tokenizer, dataset, curriculum, dataloader")

from asemnx.data.tokenizer_wrapper import create_tokenizer, SimpleCharTokenizer
from asemnx.data.dataset import ASEMNXDataset
from asemnx.data.sampler import CurriculumSampler, PackingCollator, create_dataloader

# Tokenizer
tok = create_tokenizer("simple", vocab_size=256)
check("SimpleTokenizer.encode", tok.encode("hello") == [104, 101, 108, 108, 111])
check("SimpleTokenizer.decode", tok.decode([104, 101, 108, 108, 111]) == "hello")
check("SimpleTokenizer.vocab_size", tok.vocab_size == 256)
check("SimpleTokenizer.special_tokens", tok.bos_id == 253 and tok.eos_id == 254 and tok.pad_id == 255)

# Dataset
ds = ASEMNXDataset(tok, max_seq_len=32, source="synthetic")
sample = next(iter(ds))
check("Dataset yields input_ids", sample["input_ids"].shape == (32,),
      f"shape={sample['input_ids'].shape}")
check("Dataset yields labels", sample["labels"].shape == (32,))
check("Dataset values in range", sample["input_ids"].max().item() < 256)

# Dataloader
dl = create_dataloader(ds, batch_size=4, max_seq_len=32)
batch = next(iter(dl))
check("DataLoader batches", batch["input_ids"].shape == (4, 32),
      f"shape={batch['input_ids'].shape}")

# Curriculum
cs = CurriculumSampler(max_seq_len=2048, total_steps=100)
check("Curriculum stage 0", cs.stage_name == "warmup")
for _ in range(30):
    cs.step()
check("Curriculum stage 1", cs.stage_name == "develop",
      f"step={cs.current_step}, stage={cs.stage_name}")
for _ in range(50):
    cs.step()
check("Curriculum stage 2", cs.stage_name == "challenge",
      f"step={cs.current_step}, stage={cs.stage_name}")

# ═══════════════════════════════════════════════════════════════
# 2. TRAINING LOOP
# ═══════════════════════════════════════════════════════════════
section("2. TRAINING — full trainer with gradient clipping and logging")

from asemnx.training.trainer import ASEMNXTrainer

log_dir = "__test_pipeline_logs"
trainer = ASEMNXTrainer(model, cfg, device="cpu", log_dir=log_dir)

# Synthetic data generator
def syn_data():
    while True:
        ids = torch.randint(0, 256, (4, 32))
        yield {"input_ids": ids, "labels": ids.clone()}

metrics = trainer.train_epoch(syn_data(), steps_per_epoch=20)
check("Trainer completes 20 steps", trainer.global_step == 20,
      f"step={trainer.global_step}")
check("Loss tracked", "loss" in metrics, f"metrics keys: {list(metrics.keys())}")
check("Loss is finite", 0 < metrics["loss"] < 100, f"loss={metrics['loss']:.4f}")

# ═══════════════════════════════════════════════════════════════
# 3. CHECKPOINTING
# ═══════════════════════════════════════════════════════════════
section("3. CHECKPOINTING — save, load, resume, state verification")

from asemnx.training.checkpointing import save_checkpoint, load_checkpoint, prune_checkpoints

ckpt_dir = "__test_checkpoints"
save_checkpoint(model, trainer.optimizer, 20, ckpt_dir)
check("Checkpoint saved", os.path.exists(os.path.join(ckpt_dir, "checkpoint_00000020.pt")))
check("Latest pointer exists", os.path.exists(os.path.join(ckpt_dir, "latest.json")))

# Save more and prune
save_checkpoint(model, trainer.optimizer, 40, ckpt_dir)
save_checkpoint(model, trainer.optimizer, 60, ckpt_dir)
save_checkpoint(model, trainer.optimizer, 80, ckpt_dir)
pruned = prune_checkpoints(ckpt_dir, keep_last=2)
check("Pruning works", len(pruned) == 2, f"pruned: {[os.path.basename(p) for p in pruned]}")
remaining = [f for f in os.listdir(ckpt_dir) if f.endswith(".pt")]
check("Kept 2 checkpoints", len(remaining) == 2, f"remaining: {remaining}")

# Load and verify
model2 = ASEMNXModel(cfg)
step = load_checkpoint(ckpt_dir, model2)
check("Loaded step", step == 80, f"step={step}")

# Verify weights match
orig_w = list(model.parameters())[0].data
loaded_w = list(model2.parameters())[0].data
check("Weights match after load", torch.allclose(orig_w, loaded_w, atol=1e-6))

# ═══════════════════════════════════════════════════════════════
# 4. METRICS LOGGING
# ═══════════════════════════════════════════════════════════════
section("4. METRICS LOGGING — JSON lines output")

from asemnx.training.logging_utils import MetricsLogger

ml = MetricsLogger(log_dir=log_dir, console_every=999, use_tensorboard=False)
ml.log_step(1, {"loss": 5.5, "lr": 0.001})
ml.log_step(2, {"loss": 5.3, "lr": 0.001})
ml.close()

jsonl_path = os.path.join(log_dir, "metrics.jsonl")
check("JSONL file created", os.path.exists(jsonl_path))
with open(jsonl_path) as f:
    lines = f.readlines()
check("JSONL has records", len(lines) >= 2, f"lines={len(lines)}")
record = json.loads(lines[0])
check("JSONL format correct", "step" in record and "loss" in record,
      f"keys={list(record.keys())}")

# ═══════════════════════════════════════════════════════════════
# 5. EVALUATION
# ═══════════════════════════════════════════════════════════════
section("5. EVALUATION — benchmark harness (synthetic)")

from asemnx.eval.benchmarks import ASEMNXEvaluator

evaluator = ASEMNXEvaluator(model, device="cpu", max_gen_tokens=8)

# Test needle-in-haystack (self-contained, no external data)
needle_result = evaluator.eval_needle_in_haystack(
    context_lengths=[32, 64], num_trials=2
)
check("Needle benchmark runs", needle_result.total > 0,
      f"total={needle_result.total}, accuracy={needle_result.accuracy:.1%}")
check("Needle has per-category", len(needle_result.per_category) > 0,
      f"categories: {list(needle_result.per_category.keys())}")

# ═══════════════════════════════════════════════════════════════
# 6. PROFILING
# ═══════════════════════════════════════════════════════════════
section("6. PROFILING — throughput and parameter breakdown")

from asemnx.eval.profiler import ModelProfiler

profiler = ModelProfiler(model, device="cpu", warmup_steps=1, measure_steps=3)
result = profiler.full_profile(
    batch_sizes=[2], seq_lengths=[16], vocab_size=256
)
check("Profiler returns params", result.total_params > 0,
      f"total={result.total_params:,}")
check("Profiler has breakdown", len(result.param_breakdown) > 0,
      f"components: {list(result.param_breakdown.keys())}")
check("Profiler has throughput", len(result.throughput_results) > 0)
tp = result.throughput_results[0]
check("Throughput measured", tp["tokens_per_sec"] > 0,
      f"{tp['tokens_per_sec']:.0f} tok/s, fwd={tp['fwd_ms']:.1f}ms")

# ═══════════════════════════════════════════════════════════════
# 7. QUANTIZATION
# ═══════════════════════════════════════════════════════════════
section("7. QUANTIZATION — INT8 dynamic quantization")

from asemnx.inference.quantization import quantize_model, compare_accuracy

# Build a fresh model for quantization (can't quantize already quantized)
fresh_model = ASEMNXModel(cfg)
quant_model, qr = quantize_model(fresh_model, method="dynamic_int8")
check("Quantization completes", qr.original_size_mb > 0,
      f"original={qr.original_size_mb:.1f}MB, method={qr.method}")

# Accuracy comparison
test_data = [torch.randint(0, 256, (1, 16)) for _ in range(3)]
acc = compare_accuracy(ASEMNXModel(cfg), quant_model, test_data)
check("Accuracy comparison runs", "mean_cosine_similarity" in acc,
      f"cos_sim={acc['mean_cosine_similarity']:.4f}")

# ═══════════════════════════════════════════════════════════════
# 8. INFERENCE ENGINE
# ═══════════════════════════════════════════════════════════════
section("8. INFERENCE ENGINE — single, batch, streaming")

from asemnx.inference.engine import InferenceEngine, GenerationConfig

engine = InferenceEngine(model, device="cpu")

# Single generate
gen_cfg = GenerationConfig(max_new_tokens=8, temperature=0.8, top_k=20)
prompt = torch.randint(0, 256, (1, 8))
gen_out = engine.generate(prompt, gen_cfg)
check("Single generate works", gen_out.tokens_generated == 8,
      f"generated={gen_out.tokens_generated}, {gen_out.tokens_per_sec:.0f} tok/s")

# Streaming generate
stream_tokens = list(engine.generate_stream(prompt, gen_cfg))
check("Streaming works", len(stream_tokens) > 0,
      f"streamed {len(stream_tokens)} tokens")

# Batch generate
batch_prompts = [torch.randint(0, 256, (8,)) for _ in range(3)]
batch_outs = engine.batch_generate(batch_prompts, gen_cfg)
check("Batch generate works", len(batch_outs) == 3,
      f"batch_size=3, tokens=[{', '.join(str(o.tokens_generated) for o in batch_outs)}]")

# Model info
info = engine.get_model_info()
check("Model info available", "total_params" in info, f"info: {info}")

# ═══════════════════════════════════════════════════════════════
# 9. MONITORING
# ═══════════════════════════════════════════════════════════════
section("9. MONITORING — runtime metrics and snapshots")

from asemnx.monitoring.dashboard import RuntimeMonitor

monitor = RuntimeMonitor(model=model)

# Simulate 10 requests
for i in range(10):
    monitor.record_request(
        latency_ms=15.0 + i,
        tokens_generated=8,
        reasoning_steps=1 + (i % 3),
        domain_probs=torch.softmax(torch.randn(3), dim=0),
        confidence=0.7 + 0.03 * i,
    )

snap = monitor.snapshot()
check("Monitor tracks requests", snap.total_requests == 10)
check("Monitor tracks tokens", snap.total_tokens == 80)
check("Latency p50 computed", snap.latency_p50 > 0, f"p50={snap.latency_p50:.1f}ms")
check("Latency p95 computed", snap.latency_p95 > 0, f"p95={snap.latency_p95:.1f}ms")
check("Expert utilization tracked", len(snap.expert_utilization) > 0)
check("Halt depth histogram", len(snap.halt_depth_histogram) > 0,
      f"depths={dict(snap.halt_depth_histogram)}")
check("Throughput measured", snap.tokens_per_sec > 0,
      f"{snap.tokens_per_sec:.0f} tok/s")

# ═══════════════════════════════════════════════════════════════
# 10. FAILURE ANALYSIS
# ═══════════════════════════════════════════════════════════════
section("10. FAILURE ANALYSIS — detection of injected failures")

from asemnx.monitoring.failure_analysis import FailureAnalyzer

analyzer = FailureAnalyzer(model)

# Test 1: healthy state
report = analyzer.analyze(
    domain_probs=torch.tensor([0.35, 0.35, 0.30]),
    revision_count=2,
    max_revisions=5,
)
check("Healthy state detected", not report.has_failures,
      f"failures={len(report.failures)}")

# Test 2: inject expert collapse
report = analyzer.analyze(
    domain_probs=torch.tensor([0.98, 0.01, 0.01]),
)
check("Expert collapse detected", any(f["type"] == "expert_collapse" for f in report.failures),
      f"failures={[f['type'] for f in report.failures]}")

# Test 3: inject dead expert
report = analyzer.analyze(
    domain_probs=torch.tensor([0.50, 0.499, 0.001]),
)
check("Dead expert detected", any(f["type"] == "dead_expert" for f in report.failures),
      f"failures={[f['type'] for f in report.failures]}")

# Test 4: verifier deadlock
report = analyzer.analyze(revision_count=5, max_revisions=5)
check("Verifier deadlock detected", any(f["type"] == "verifier_deadlock" for f in report.failures))

# Test 5: calibration drift
report = analyzer.analyze(confidence=0.95, actual_accuracy=0.50)
check("Calibration drift detected", any(f["type"] == "calibration_drift" for f in report.failures),
      f"gaps detected correctly")

# Test 6: clean parameter health
report = analyzer.analyze()
param_issues = [f for f in report.failures if f["type"].startswith("param_")]
check("No parameter corruption", len(param_issues) == 0)

# ═══════════════════════════════════════════════════════════════
# 11. RELIABILITY GUARD
# ═══════════════════════════════════════════════════════════════
section("11. RELIABILITY — health checks and graceful degradation")

from asemnx.inference.reliability import ReliabilityGuard, ReliabilityConfig

guard = ReliabilityGuard(model, ReliabilityConfig(
    ltm_max_weight_norm=100.0,
    load_threshold_concurrent=2,
))

# Healthy check
health = guard.check_health()
check("Model is healthy", health.healthy, f"warnings={health.warnings}")

# Save clean LTM
guard.save_clean_ltm_state()
check("Clean LTM state saved", guard._last_clean_ltm_state is not None)

# Graceful degradation
overrides = guard.get_degraded_budget(current_concurrent=1)
check("No degradation at low load", overrides is None)

overrides = guard.get_degraded_budget(current_concurrent=4)
check("Degradation at high load", overrides is not None,
      f"overrides={overrides}")

overrides_heavy = guard.get_degraded_budget(current_concurrent=5)
check("Heavy degradation at very high load", overrides_heavy is not None and len(overrides_heavy) > len(overrides or {}),
      f"overrides={overrides_heavy}")

# Wrapped generate
gen_result = guard.wrap_generate(model.generate, prompt, max_new_tokens=4, temperature=0.5)
check("Wrapped generate works", gen_result.shape[1] > prompt.shape[1],
      f"output shape={gen_result.shape}")

# ═══════════════════════════════════════════════════════════════
# 12. ABLATION FRAMEWORK
# ═══════════════════════════════════════════════════════════════
section("12. ABLATION FRAMEWORK — config override engine")

from asemnx.eval.ablation_runner import AblationRunner, STANDARD_ABLATIONS
import copy

runner = AblationRunner(
    base_config=cfg,
    train_steps=5,  # tiny for speed
    eval_samples=2,
    output_dir="__test_ablations",
)
check("Ablation runner created", len(runner.ablations) == 8,
      f"ablations: {[a.name for a in runner.ablations]}")

# Test config override
overridden = runner._apply_overrides(cfg, {"reasoning": {"max_recurrent_steps": 1}})
check("Config override works", overridden.reasoning.max_recurrent_steps == 1)
check("Original preserved", cfg.reasoning.max_recurrent_steps == 2)

# ═══════════════════════════════════════════════════════════════
# CLEANUP
# ═══════════════════════════════════════════════════════════════
for d in ["__test_pipeline_logs", "__test_checkpoints", "__test_ablations"]:
    if os.path.exists(d):
        shutil.rmtree(d, ignore_errors=True)

# ═══════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════
section("FINAL PIPELINE AUDIT SUMMARY")

passed = sum(1 for _, ok, _ in results if ok)
failed = sum(1 for _, ok, _ in results if not ok)
total = len(results)

print(f"\n  {PASS} PASSED: {passed}/{total}")
if failed:
    print(f"  {FAIL} FAILED: {failed}/{total}")
    for name, ok, detail in results:
        if not ok:
            print(f"       X {name}: {detail}")
else:
    print(f"  No failures.")

print(f"\n  VERDICT: {'FULL PIPELINE VALIDATED' if failed == 0 else 'ISSUES FOUND'}")
print(f"{'='*70}")
