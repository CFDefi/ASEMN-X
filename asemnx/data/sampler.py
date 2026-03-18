"""Sampling strategies for ASEMN-X training.

CurriculumSampler — stages training by difficulty over time.
DomainMixSampler — controls domain proportions.
PackingCollator — collates packed sequences into batches.
"""

from __future__ import annotations

import random
import torch
from torch.utils.data import Sampler
from typing import Iterator, Optional
from dataclasses import dataclass, field


@dataclass
class CurriculumStage:
    """One stage of curriculum learning."""
    name: str
    max_seq_len: int           # sequences up to this length
    domain_weights: dict[str, float]  # domain → sampling weight
    start_fraction: float      # when this stage starts (0-1 of total training)
    end_fraction: float        # when this stage ends


class CurriculumSampler:
    """Difficulty-aware curriculum sampler.

    Stages:
      Phase 1 (0-25%):   Short sequences, simple text, single-domain focus
      Phase 2 (25-75%):  Medium length, mixed domains (code, math, reasoning)
      Phase 3 (75-100%): Full length, hard problems, multi-step reasoning

    Args:
        max_seq_len: maximum possible sequence length
        stages: custom stages, or None for default 3-phase curriculum
    """

    DEFAULT_STAGES = [
        CurriculumStage(
            name="warmup",
            max_seq_len=512,
            domain_weights={"text": 0.7, "code": 0.15, "math": 0.15},
            start_fraction=0.0,
            end_fraction=0.25,
        ),
        CurriculumStage(
            name="develop",
            max_seq_len=1024,
            domain_weights={"text": 0.3, "code": 0.25, "math": 0.25, "reasoning": 0.2},
            start_fraction=0.25,
            end_fraction=0.75,
        ),
        CurriculumStage(
            name="challenge",
            max_seq_len=2048,
            domain_weights={"text": 0.2, "code": 0.2, "math": 0.2, "reasoning": 0.3, "planning": 0.1},
            start_fraction=0.75,
            end_fraction=1.0,
        ),
    ]

    def __init__(
        self,
        max_seq_len: int = 2048,
        total_steps: int = 100000,
        stages: Optional[list[CurriculumStage]] = None,
    ):
        self.max_seq_len = max_seq_len
        self.total_steps = total_steps
        self.stages = stages or self.DEFAULT_STAGES
        self._current_step = 0

    def get_current_stage(self) -> CurriculumStage:
        """Return the active curriculum stage based on current step."""
        frac = self._current_step / max(1, self.total_steps)
        for stage in reversed(self.stages):
            if frac >= stage.start_fraction:
                return stage
        return self.stages[0]

    def get_effective_max_len(self) -> int:
        """Current max sequence length for this phase."""
        stage = self.get_current_stage()
        return min(stage.max_seq_len, self.max_seq_len)

    def get_domain_weights(self) -> dict[str, float]:
        """Current domain sampling weights."""
        return self.get_current_stage().domain_weights

    def step(self) -> None:
        """Advance training step counter."""
        self._current_step += 1

    @property
    def current_step(self) -> int:
        return self._current_step

    @property
    def stage_name(self) -> str:
        return self.get_current_stage().name


class DomainMixSampler:
    """Samples from multiple domain-specific data sources based on weights.

    Args:
        domain_iterators: dict mapping domain name → data iterator
        weights: dict mapping domain name → sampling probability
    """

    def __init__(
        self,
        domain_iterators: dict[str, Iterator],
        weights: Optional[dict[str, float]] = None,
    ):
        self.domains = list(domain_iterators.keys())
        self.iterators = domain_iterators
        if weights:
            total = sum(weights.values())
            self.weights = [weights.get(d, 1.0) / total for d in self.domains]
        else:
            self.weights = [1.0 / len(self.domains)] * len(self.domains)

    def update_weights(self, weights: dict[str, float]) -> None:
        """Update domain sampling weights (e.g. from curriculum)."""
        total = sum(weights.values())
        self.weights = [weights.get(d, 0.0) / total for d in self.domains]

    def sample(self) -> dict:
        """Sample one batch from a randomly chosen domain."""
        domain = random.choices(self.domains, weights=self.weights, k=1)[0]
        return next(self.iterators[domain])

    def __iter__(self) -> Iterator[dict]:
        while True:
            yield self.sample()


class PackingCollator:
    """Collates a list of packed samples into a batch tensor.

    Handles the case where samples may have different lengths
    (shouldn't happen with packing, but safety).

    Args:
        pad_id: padding token ID
        max_seq_len: maximum sequence length
    """

    def __init__(self, pad_id: int = 0, max_seq_len: int = 2048):
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len

    def __call__(self, batch: list[dict]) -> dict:
        """Collate samples into batched tensors.

        Args:
            batch: list of dicts with "input_ids" and "labels" tensors

        Returns:
            dict with batched "input_ids" and "labels"
        """
        input_ids = torch.stack([s["input_ids"][:self.max_seq_len] for s in batch])
        labels = torch.stack([s["labels"][:self.max_seq_len] for s in batch])
        return {"input_ids": input_ids, "labels": labels}


def create_dataloader(
    dataset,
    batch_size: int = 8,
    num_workers: int = 0,
    pad_id: int = 0,
    max_seq_len: int = 2048,
) -> torch.utils.data.DataLoader:
    """Create a dataloader with packing collator.

    Args:
        dataset: ASEMNXDataset or PreTokenizedDataset
        batch_size: samples per batch
        num_workers: data loading workers
        pad_id: padding token ID
        max_seq_len: max sequence length

    Returns:
        DataLoader yielding {"input_ids": (B, T), "labels": (B, T)}
    """
    collator = PackingCollator(pad_id, max_seq_len)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
