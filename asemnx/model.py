"""ASEMN-X top-level model — orchestrates the full forward pass.

Pipeline:
    1. Perception → domain + difficulty
    2. Compute governor → budget
    3. Hybrid backbone → hidden states
    4. Hierarchical MoE → expert-enriched states
    5. Memory read (working + episodic + LTM)
    6. Latent reasoning loop (iterative refinement, optional tree search)
    7. Verifier loop (propose → critique → revise → verify)
    8. Output generation (speculative decode + calibration)
    9. Memory write (update episodic + LTM)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Optional

from .config import ASEMNXConfig

# Layer imports
from .perception.tokenizer import ModalityEncoder
from .perception.domain_detector import DomainDetector
from .perception.difficulty_estimator import DifficultyEstimator
from .perception.cache import CacheLookup, KVCache

from .layers.hybrid_block import HybridBackbone

from .experts.router import HierarchicalRouter
from .experts.expert_pool import ExpertPool
from .experts.balancing import load_balancing_loss

from .reasoning.iterative_refiner import IterativeRefiner
from .reasoning.tree_search import TreeSearchReasoner

from .memory.working_memory import WorkingMemory
from .memory.episodic_memory import EpisodicMemory
from .memory.neural_ltm import NeuralLongTermMemory
from .memory.compressor import SummaryCompressor

from .verifier.symbolic_checker import SymbolicChecker
from .verifier.reward_model import RewardReasoningModel
from .verifier.world_model import WorldModelHead
from .verifier.consistency import ConsistencyMonitor

from .output.speculative_decoder import SpeculativeDecoder
from .output.calibration import ConfidenceCalibrator
from .output.generator import AnswerGenerator
from .output.tool_interface import ToolActionInterface

from .governor.compute_governor import ComputeGovernor, InferenceBudget


@dataclass
class ASEMNXOutput:
    """Full output of the ASEMN-X model."""
    logits: torch.Tensor                # (batch, seq_len, vocab_size)
    loss: Optional[torch.Tensor] = None
    auxiliary_losses: Optional[dict[str, torch.Tensor]] = None
    confidence: Optional[torch.Tensor] = None
    reasoning_steps: Optional[torch.Tensor] = None
    domain_probs: Optional[torch.Tensor] = None
    verifier_passed: Optional[torch.Tensor] = None
    world_model_score: Optional[torch.Tensor] = None
    consistency_score: Optional[torch.Tensor] = None
    action_output: Optional[object] = None
    revision_count: int = 0


class ASEMNXModel(nn.Module):
    """ASEMN-X: Adaptive Sparse Expert Memory Network with eXtreme Test-Time Reasoning.

    A hierarchical sparse expert architecture with:
        - Hybrid attention/SSM sequence modeling
        - Latent recurrent reasoning with optional tree search
        - Learned long-term memory (Titans-style)
        - Multi-source retrieval
        - Full propose → critique → revise → verify loop
        - World-model planning
        - Verifier-guided adaptive inference
    """

    def __init__(self, config: ASEMNXConfig):
        super().__init__()
        self.config = config
        d = config.d_model

        # ── Layer A: Perception ──
        self.encoder = ModalityEncoder(
            config.vocab_size, d, config.max_seq_len, config.dropout
        )
        self.domain_detector = DomainDetector(d, config.experts.num_domain_families)
        self.difficulty_estimator = DifficultyEstimator(d)
        self.cache_manager = CacheLookup(config.max_seq_len)

        # ── Layer B: Hybrid Backbone ──
        self.backbone = HybridBackbone(
            d_model=d,
            num_macro_blocks=config.num_macro_blocks,
            num_heads=config.attention.num_heads,
            head_dim=config.attention.head_dim,
            num_kv_heads=config.attention.num_kv_heads,
            d_state=config.ssm.d_state,
            d_conv=config.ssm.d_conv,
            ssm_expand=config.ssm.expand_factor,
            dropout=config.dropout,
            use_rope=config.attention.use_rope,
        )

        # ── Layer C: Hierarchical Sparse Expert Fabric ──
        self.router = HierarchicalRouter(
            d, config.experts.num_domain_families,
            config.experts.experts_per_family,
            config.experts.top_k_experts,
        )
        self.expert_pool = ExpertPool(
            d, config.experts.num_domain_families,
            config.experts.experts_per_family,
            config.experts.lightweight_dim_ratio,
            config.experts.heavy_dim_ratio,
        )

        # ── Layer D: Latent Reasoning Core ──
        self.refiner = IterativeRefiner(
            d, config.reasoning.max_recurrent_steps,
            config.reasoning.halt_threshold,
        )
        self.tree_searcher = TreeSearchReasoner(
            d, config.reasoning.beam_width,
            config.reasoning.max_tree_depth,
        )

        # ── Layer E: Memory System ──
        self.working_memory = WorkingMemory(d, config.memory.working_memory_slots)
        self.episodic_memory = EpisodicMemory(
            d, config.memory.episodic_capacity,
            config.memory.episodic_top_k,
        )
        self.neural_ltm = NeuralLongTermMemory(
            d, config.memory.neural_ltm_size,
            config.memory.neural_ltm_lr,
        )
        self.compressor = SummaryCompressor(d, config.memory.compress_ratio)

        # ── Layer F: Verifier & Planner ──
        self.symbolic_checker = SymbolicChecker(d)
        self.reward_model = RewardReasoningModel(d, config.verifier.reward_hidden_dim)
        self.world_model = WorldModelHead(
            d, config.verifier.world_model_d_state,
            config.verifier.world_model_horizon,
        )
        self.consistency_monitor = ConsistencyMonitor(d)

        # Revision network — refines hidden state based on verification feedback
        self.revision_net = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.GELU(),
            nn.LayerNorm(d),
        )

        # ── Layer G: Output ──
        self.spec_decoder = SpeculativeDecoder(d, config.vocab_size)
        self.calibrator = ConfidenceCalibrator(d)
        self.generator = AnswerGenerator(d, config.vocab_size)
        self.tool_interface = ToolActionInterface(d)

        # ── Governor ──
        self.governor = ComputeGovernor(
            config.governor.difficulty_thresholds,
            config.governor.min_reasoning_steps,
            config.governor.max_reasoning_steps,
            config.governor.enable_verifier_threshold,
        )

    def _run_backbone_and_experts(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        domain_probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Stages 3-4: Backbone + expert enrichment."""
        aux = {}
        hidden, all_kv = self.backbone(x, cos, sin)
        routing = self.router(hidden, domain_probs)
        hidden = self.expert_pool(hidden, routing)
        aux["balance"] = load_balancing_loss(
            routing, self.config.experts.experts_per_family
        )
        return hidden, routing, aux

    def _run_memory_read(
        self, hidden: torch.Tensor, budget: InferenceBudget
    ) -> torch.Tensor:
        """Stage 5: Read from all memory systems."""
        B = hidden.size(0)
        wm = self.working_memory.initialize(B, hidden.device)
        hidden = self.working_memory.read(wm, hidden)

        if budget.enable_retrieval:
            retrieved, retrieval_scores = self.episodic_memory.retrieve(hidden)
            hidden = self.episodic_memory.inject(hidden, retrieved)

        hidden = self.neural_ltm.read(hidden)
        return hidden

    def _run_reasoning(
        self,
        hidden: torch.Tensor,
        context: torch.Tensor,
        budget: InferenceBudget,
    ) -> tuple[torch.Tensor, dict]:
        """Stage 6: Latent reasoning — iterative refinement + optional tree search."""
        aux = {}

        # Iterative refinement
        refine_out = self.refiner(
            hidden, context, budget_steps=budget.reasoning_steps
        )
        hidden = refine_out.refined_state
        aux["halt"] = refine_out.halt_remainders.mean()
        aux["_reasoning_steps"] = refine_out.num_steps_taken

        # Optional tree search for hard problems
        if budget.enable_tree_search:
            score_fn = lambda s: self.reward_model(s).combined_score
            tree_result = self.tree_searcher(hidden, score_fn=score_fn)
            hidden = tree_result.best_state

        return hidden, aux

    def _run_verifier_loop(
        self,
        hidden: torch.Tensor,
        context: torch.Tensor,
        budget: InferenceBudget,
    ) -> tuple[torch.Tensor, dict, int]:
        """Stage 7: Full propose → critique → revise → verify loop.

        The model:
        1. Proposes a solution (current hidden state)
        2. Symbolic checker evaluates constraints
        3. Reward model scores quality
        4. If check fails or score is low, revises via revision_net
        5. Repeats up to `num_candidates` times
        """
        aux = {}
        max_revisions = budget.num_candidates  # use candidate count as revision budget
        revision_count = 0

        for _ in range(max_revisions):
            # Critique: check symbolic constraints
            check = self.symbolic_checker(hidden)

            # Critique: score with reward model
            reward = self.reward_model(hidden)
            aux["reward"] = -reward.combined_score.mean()

            # If passed and high quality, accept
            if check.passed.all() and reward.combined_score.mean() > 0.0:
                break

            # Revise: use symbolic feedback to guide revision
            # Pack check confidence as a feedback signal
            feedback = hidden * check.confidence.unsqueeze(1).unsqueeze(2)
            combined = torch.cat([hidden, feedback], dim=-1)
            hidden = self.revision_net(combined)
            revision_count += 1

        # Store final check results
        final_check = self.symbolic_checker(hidden)
        aux["_verifier_passed"] = final_check.passed
        aux["_check_confidence"] = final_check.confidence

        return hidden, aux, revision_count

    def _run_world_model(
        self, hidden: torch.Tensor, budget: InferenceBudget
    ) -> tuple[torch.Tensor, dict]:
        """Stage 7b: World-model rollout for planning tasks."""
        aux = {}
        if budget.enable_world_model:
            rollout = self.world_model.rollout(hidden)
            aux["world_model"] = -rollout.total_score.mean()
            aux["_world_model_score"] = rollout.total_score
        return hidden, aux

    def _run_multi_candidate(
        self, hidden: torch.Tensor, budget: InferenceBudget
    ) -> tuple[torch.Tensor, dict]:
        """Generate multiple candidates and rerank with reward + consistency."""
        aux = {}
        if budget.num_candidates <= 1:
            return hidden, aux

        # Generate diverse candidates via small perturbations + reward scoring
        candidates = [hidden]
        for i in range(budget.num_candidates - 1):
            noise = torch.randn_like(hidden) * 0.01 * (i + 1)
            candidate = hidden + noise
            # Refine the perturbed candidate slightly
            candidates.append(candidate)

        # Consistency check across candidates
        consistency = self.consistency_monitor(candidates)
        aux["_consistency_score"] = consistency.consistency_score

        # Rerank with reward model
        best_idx, scores = self.reward_model.rerank(candidates)
        hidden = candidates[best_idx]

        return hidden, aux

    def _run_output(
        self, hidden: torch.Tensor, budget: InferenceBudget
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, object]:
        """Stage 8: Output generation with speculative decoding + calibration."""
        # Use speculative decoder for logits (main verification head)
        logits = self.spec_decoder.get_logits(hidden)

        # Calibrate
        calibrated_probs, confidence = self.calibrator(logits, hidden)

        # Check if action/tool call is needed
        action_out = self.tool_interface(hidden)

        return logits, calibrated_probs, confidence, action_out

    def _run_memory_write(self, hidden: torch.Tensor) -> None:
        """Stage 9: Update all persistent memory systems."""
        B = hidden.size(0)

        # Compress and store in episodic memory
        compressed = self.compressor(hidden)
        self.episodic_memory.insert(compressed.detach().mean(dim=1))

        # Update neural long-term memory
        self.neural_ltm.write(hidden)

        # Update working memory
        wm = self.working_memory.initialize(B, hidden.device)
        self.working_memory.write(wm, hidden.detach())

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> ASEMNXOutput:
        """Full forward pass through the ASEMN-X pipeline.

        Args:
            input_ids: (batch, seq_len) — tokenized input
            labels: (batch, seq_len) — target token ids for training

        Returns:
            ASEMNXOutput with logits, losses, and metadata
        """
        B, T = input_ids.shape
        aux_losses = {}

        # ═══════════════════════════════════════════
        # 1. PERCEPTION — encode, detect domain/difficulty
        # ═══════════════════════════════════════════
        x, cos, sin = self.encoder(input_ids)
        domain_probs = self.domain_detector(x)
        diff_estimate = self.difficulty_estimator(x)

        # ═══════════════════════════════════════════
        # 2. GOVERNOR — allocate compute budget
        # ═══════════════════════════════════════════
        budgets = self.governor(diff_estimate)
        budget = self.governor.aggregate_budget(budgets)

        # ═══════════════════════════════════════════
        # 3-4. HYBRID BACKBONE + MoE
        # ═══════════════════════════════════════════
        hidden, routing, backbone_aux = self._run_backbone_and_experts(
            x, cos, sin, domain_probs
        )
        aux_losses.update(backbone_aux)

        # ═══════════════════════════════════════════
        # 5. MEMORY READ
        # ═══════════════════════════════════════════
        hidden = self._run_memory_read(hidden, budget)

        # ═══════════════════════════════════════════
        # 6. LATENT REASONING
        # ═══════════════════════════════════════════
        hidden, reasoning_aux = self._run_reasoning(hidden, x, budget)
        aux_losses.update(reasoning_aux)
        reasoning_steps = reasoning_aux.get("_reasoning_steps")

        # ═══════════════════════════════════════════
        # 7. VERIFIER LOOP — propose → critique → revise → verify
        # ═══════════════════════════════════════════
        revision_count = 0
        if budget.enable_verifier:
            hidden, verifier_aux, revision_count = self._run_verifier_loop(
                hidden, x, budget
            )
            aux_losses.update({
                k: v for k, v in verifier_aux.items() if not k.startswith("_")
            })

        # 7b. World model rollout
        hidden, world_aux = self._run_world_model(hidden, budget)
        aux_losses.update({
            k: v for k, v in world_aux.items() if not k.startswith("_")
        })

        # 7c. Multi-candidate generation + reranking
        hidden, candidate_aux = self._run_multi_candidate(hidden, budget)

        # ═══════════════════════════════════════════
        # 8. OUTPUT — speculative decode + calibrate
        # ═══════════════════════════════════════════
        logits, calibrated_probs, confidence, action_out = self._run_output(
            hidden, budget
        )

        # ═══════════════════════════════════════════
        # 9. MEMORY WRITE
        # ═══════════════════════════════════════════
        self._run_memory_write(hidden)

        # ═══════════════════════════════════════════
        # LOSS — if training
        # ═══════════════════════════════════════════
        loss = None
        if labels is not None:
            # Language modeling loss
            shift_logits = logits[:, :-1].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = nn.functional.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            aux_losses["lm"] = lm_loss

            # Combined loss with all components
            w = self.config.training.loss_weights
            loss = (
                w.lm * lm_loss
                + w.balance * aux_losses.get("balance", 0.0)
                + w.halt * aux_losses.get("halt", 0.0)
                + w.reward * aux_losses.get("reward", 0.0)
                + w.world_model * aux_losses.get("world_model", 0.0)
            )

        return ASEMNXOutput(
            logits=logits,
            loss=loss,
            auxiliary_losses=aux_losses,
            confidence=confidence,
            reasoning_steps=reasoning_steps,
            domain_probs=domain_probs,
            verifier_passed=verifier_aux.get("_verifier_passed") if budget.enable_verifier else None,
            world_model_score=world_aux.get("_world_model_score"),
            consistency_score=candidate_aux.get("_consistency_score"),
            action_output=action_out,
            revision_count=revision_count,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 50,
        use_speculative: bool = True,
    ) -> torch.Tensor:
        """Autoregressive generation with full ASEMN-X pipeline.

        Args:
            input_ids: (batch, seq_len) — prompt tokens
            max_new_tokens: maximum tokens to generate
            temperature: sampling temperature
            top_k: top-k filtering
            use_speculative: whether to use speculative decoding

        Returns:
            generated_ids: (batch, seq_len + max_new_tokens)
        """
        self.eval()
        generated = input_ids

        for _ in range(max_new_tokens):
            # Truncate to max_seq_len if needed
            if generated.size(1) > self.config.max_seq_len:
                context = generated[:, -self.config.max_seq_len:]
            else:
                context = generated

            output = self.forward(context)
            next_logits = output.logits[:, -1, :]  # (B, vocab)

            # Temperature scaling
            if temperature != 1.0:
                next_logits = next_logits / temperature

            # Top-k filtering
            if top_k > 0:
                top_k_logits, top_k_indices = next_logits.topk(top_k, dim=-1)
                next_logits = torch.full_like(next_logits, float("-inf"))
                next_logits.scatter_(-1, top_k_indices, top_k_logits)

            # Sample
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)
            generated = torch.cat([generated, next_token], dim=1)

        return generated

    def count_parameters(self) -> dict[str, int]:
        """Count parameters by component."""
        counts = {}
        component_map = {
            "perception": [self.encoder, self.domain_detector, self.difficulty_estimator],
            "backbone": [self.backbone],
            "experts": [self.router, self.expert_pool],
            "reasoning": [self.refiner, self.tree_searcher],
            "memory": [self.working_memory, self.episodic_memory, self.neural_ltm, self.compressor],
            "verifier": [self.symbolic_checker, self.reward_model, self.world_model,
                         self.consistency_monitor, self.revision_net],
            "output": [self.spec_decoder, self.calibrator, self.generator, self.tool_interface],
        }
        for name, modules in component_map.items():
            counts[name] = sum(
                sum(p.numel() for p in m.parameters()) for m in modules
            )
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts
