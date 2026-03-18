"""Layer A — Cache lookup.

KV cache manager for inference reuse. Stores past hidden states keyed
by layer index for efficient autoregressive generation.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class KVCache:
    """Stores key-value pairs for each layer."""

    keys: dict[int, torch.Tensor] = field(default_factory=dict)
    values: dict[int, torch.Tensor] = field(default_factory=dict)
    seq_offset: int = 0

    def update(
        self,
        layer_idx: int,
        new_keys: torch.Tensor,
        new_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new KV and return the full accumulated KV tensors."""
        if layer_idx in self.keys:
            self.keys[layer_idx] = torch.cat([self.keys[layer_idx], new_keys], dim=-2)
            self.values[layer_idx] = torch.cat([self.values[layer_idx], new_values], dim=-2)
        else:
            self.keys[layer_idx] = new_keys
            self.values[layer_idx] = new_values
        return self.keys[layer_idx], self.values[layer_idx]

    def get(self, layer_idx: int) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Retrieve cached KV for a layer, or (None, None)."""
        return self.keys.get(layer_idx), self.values.get(layer_idx)

    def clear(self) -> None:
        self.keys.clear()
        self.values.clear()
        self.seq_offset = 0

    @property
    def max_cached_len(self) -> int:
        if not self.keys:
            return 0
        first_key = next(iter(self.keys.values()))
        return first_key.size(-2)


class CacheLookup(torch.nn.Module):
    """Manages KV cache creation and lookup for the model."""

    def __init__(self, max_seq_len: int = 2048):
        super().__init__()
        self.max_seq_len = max_seq_len

    def create_cache(self) -> KVCache:
        """Create a fresh empty cache."""
        return KVCache()

    def should_evict(self, cache: KVCache) -> bool:
        """Check if cache has exceeded max sequence length."""
        return cache.max_cached_len >= self.max_seq_len
