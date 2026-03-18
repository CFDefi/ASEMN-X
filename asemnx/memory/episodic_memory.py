"""Layer E — Episodic retrieval memory.

Vector store of past interaction embeddings with nearest-neighbour
retrieval and gated injection into hidden states.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EpisodicMemory(nn.Module):
    """Episodic memory with vector-similarity retrieval.

    Stores compressed representations of past interactions and retrieves
    the most relevant ones for the current context.
    """

    def __init__(
        self,
        d_model: int,
        capacity: int = 10000,
        top_k: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.capacity = capacity
        self.top_k = top_k

        # Projection for queries and keys
        self.query_proj = nn.Linear(d_model, d_model, bias=False)
        self.key_proj = nn.Linear(d_model, d_model, bias=False)

        # Gated injection
        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.inject_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

        # Memory bank (non-parametric, updated at runtime)
        self.register_buffer(
            "memory_bank",
            torch.zeros(capacity, d_model),
            persistent=False,
        )
        self.register_buffer(
            "memory_count",
            torch.tensor(0, dtype=torch.long),
            persistent=False,
        )

    @torch.no_grad()
    def insert(self, embeddings: torch.Tensor) -> None:
        """Insert new embeddings into the memory bank.

        Args:
            embeddings: (N, d_model) — compressed representations to store
        """
        N = embeddings.size(0)
        device = self.memory_bank.device
        embeddings = embeddings.detach().to(device)

        start = self.memory_count.item() % self.capacity
        end = min(start + N, self.capacity)
        actual = end - start

        self.memory_bank[start:end] = embeddings[:actual]
        if actual < N:
            overflow = N - actual
            self.memory_bank[:overflow] = embeddings[actual:]
        self.memory_count += N

    def retrieve(self, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Retrieve top-k most similar memories.

        Args:
            query: (batch, seq_len, d_model)

        Returns:
            retrieved: (batch, top_k, d_model)
            scores: (batch, top_k)
        """
        B, T, D = query.shape

        # Pool query to single vector
        q = self.query_proj(query.mean(dim=1))  # (B, D)
        q = F.normalize(q, dim=-1)

        # Compute similarity against memory bank
        valid_count = min(self.memory_count.item(), self.capacity)
        if valid_count == 0:
            return (
                torch.zeros(B, self.top_k, D, device=query.device),
                torch.zeros(B, self.top_k, device=query.device),
            )

        keys = self.key_proj(self.memory_bank[:valid_count])
        keys = F.normalize(keys, dim=-1)

        sim = torch.matmul(q, keys.t())  # (B, valid_count)
        k = min(self.top_k, valid_count)
        scores, indices = sim.topk(k, dim=1)

        retrieved = self.memory_bank[indices]  # (B, k, D)

        # Pad if needed
        if k < self.top_k:
            pad_size = self.top_k - k
            retrieved = F.pad(retrieved, (0, 0, 0, pad_size))
            scores = F.pad(scores, (0, pad_size))

        return retrieved, scores

    def inject(
        self,
        x: torch.Tensor,
        retrieved: torch.Tensor,
    ) -> torch.Tensor:
        """Gate-inject retrieved memories into hidden states.

        Args:
            x: (batch, seq_len, d_model)
            retrieved: (batch, top_k, d_model)

        Returns:
            enriched: (batch, seq_len, d_model)
        """
        # Pool retrieved into a context vector
        context = retrieved.mean(dim=1, keepdim=True)  # (B, 1, D)
        context = context.expand_as(x)

        combined = torch.cat([x, self.inject_proj(context)], dim=-1)
        gate = self.gate(combined)
        enriched = x + gate * context
        return self.norm(enriched)
