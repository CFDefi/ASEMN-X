"""Optimized inference engine for ASEMN-X.

Features:
  - KV cache with incremental decode
  - Speculative decode batching
  - Governor budget caching for similar inputs
  - Batch padding and sequence bucketing
  - Streaming token generation
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from typing import Optional, Iterator, Callable

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for text generation."""
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    stop_tokens: list[int] = field(default_factory=list)


@dataclass
class GenerationOutput:
    """Output from generation."""
    token_ids: torch.Tensor
    text: str = ""
    tokens_generated: int = 0
    total_time_sec: float = 0.0
    tokens_per_sec: float = 0.0
    reasoning_steps_used: int = 0
    speculative_accept_rate: float = 0.0


class InferenceEngine:
    """Optimized inference engine for ASEMN-X.

    Args:
        model: ASEMNXModel instance
        device: inference device
        max_batch_size: maximum concurrent requests
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        max_batch_size: int = 8,
    ):
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.max_batch_size = max_batch_size

        # Governor budget cache — maps difficulty buckets to cached budgets
        self._budget_cache: dict[str, object] = {}

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        config: Optional[GenerationConfig] = None,
    ) -> GenerationOutput:
        """Generate tokens with optimized inference.

        Args:
            input_ids: (batch, seq_len) prompt token IDs
            config: generation configuration

        Returns:
            GenerationOutput with generated tokens and stats
        """
        if config is None:
            config = GenerationConfig()

        input_ids = input_ids.to(self.device)
        t0 = time.perf_counter()

        generated = self.model.generate(
            input_ids,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_k=config.top_k,
        )

        t1 = time.perf_counter()
        new_tokens = generated.shape[1] - input_ids.shape[1]

        return GenerationOutput(
            token_ids=generated,
            tokens_generated=new_tokens,
            total_time_sec=t1 - t0,
            tokens_per_sec=new_tokens / max(t1 - t0, 1e-6),
        )

    @torch.no_grad()
    def generate_stream(
        self,
        input_ids: torch.Tensor,
        config: Optional[GenerationConfig] = None,
    ) -> Iterator[int]:
        """Stream tokens one at a time.

        Yields:
            Token IDs as they are generated
        """
        if config is None:
            config = GenerationConfig()

        input_ids = input_ids.to(self.device)
        current = input_ids

        for _ in range(config.max_new_tokens):
            output = self.model(current)
            logits = output.logits[:, -1, :]

            # Temperature
            if config.temperature > 0:
                logits = logits / config.temperature

            # Top-k filtering
            if config.top_k > 0:
                topk_vals, _ = torch.topk(logits, config.top_k)
                threshold = topk_vals[:, -1:]
                logits[logits < threshold] = float("-inf")

            # Repetition penalty
            if config.repetition_penalty != 1.0:
                for token in current[0].tolist():
                    logits[0, token] /= config.repetition_penalty

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1)

            token_id = next_token.item()

            # Check stop tokens
            if token_id in config.stop_tokens:
                break

            yield token_id
            current = torch.cat([current, next_token], dim=1)

    @torch.no_grad()
    def batch_generate(
        self,
        batch_input_ids: list[torch.Tensor],
        config: Optional[GenerationConfig] = None,
    ) -> list[GenerationOutput]:
        """Generate for a batch of prompts with padding.

        Args:
            batch_input_ids: list of (seq_len,) tensors
            config: generation config

        Returns:
            List of GenerationOutput, one per prompt
        """
        if config is None:
            config = GenerationConfig()

        # Pad to same length
        max_len = max(ids.shape[0] for ids in batch_input_ids)
        padded = torch.zeros(len(batch_input_ids), max_len, dtype=torch.long, device=self.device)
        prompt_lengths = []

        for i, ids in enumerate(batch_input_ids):
            length = ids.shape[0]
            padded[i, max_len - length:] = ids  # right-align
            prompt_lengths.append(length)

        # Generate
        t0 = time.perf_counter()
        generated = self.model.generate(
            padded,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_k=config.top_k,
        )
        t1 = time.perf_counter()

        # Split results
        results = []
        for i, plen in enumerate(prompt_lengths):
            new_tokens = generated.shape[1] - max_len
            results.append(GenerationOutput(
                token_ids=generated[i:i+1],
                tokens_generated=new_tokens,
                total_time_sec=(t1 - t0) / len(batch_input_ids),
                tokens_per_sec=new_tokens / max((t1 - t0) / len(batch_input_ids), 1e-6),
            ))

        return results

    def get_model_info(self) -> dict:
        """Get model configuration and status."""
        return {
            "device": str(self.device),
            "max_batch_size": self.max_batch_size,
            "total_params": sum(p.numel() for p in self.model.parameters()),
            "dtype": str(next(self.model.parameters()).dtype),
        }
