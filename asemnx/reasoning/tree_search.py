"""Layer D — Tree/beam search reasoning for hard problems.

Generates candidate reasoning branches, scores with reward model,
and prunes to find the best reasoning path.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from dataclasses import dataclass
from typing import Optional, Callable


@dataclass
class TreeSearchResult:
    """Output of tree search reasoning."""
    best_state: torch.Tensor        # (batch, seq_len, d_model)
    best_score: torch.Tensor        # (batch,)
    all_scores: list[torch.Tensor]  # scores at each depth
    num_candidates_explored: int


class TreeSearchReasoner(nn.Module):
    """Optional beam/tree expansion for hard problems.

    At each depth:
        1. Expand current beams into multiple candidates
        2. Score candidates using a reward function
        3. Keep top-k beams

    This is activated only when the compute governor determines the
    problem is hard enough to justify the extra cost.
    """

    def __init__(
        self,
        d_model: int,
        beam_width: int = 4,
        max_depth: int = 3,
    ):
        super().__init__()
        self.beam_width = beam_width
        self.max_depth = max_depth

        # Branch generator: produces multiple candidate continuations
        self.branch_net = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

        # Diversity noise for generating distinct branches
        self.branch_heads = nn.ModuleList([
            nn.Linear(d_model, d_model, bias=False)
            for _ in range(beam_width)
        ])

        self.merge = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        score_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> TreeSearchResult:
        """
        Args:
            x: (batch, seq_len, d_model) — initial state
            score_fn: callable that scores a state → (batch,) scalar

        Returns:
            TreeSearchResult
        """
        B, T, D = x.shape
        device = x.device

        # Simple scoring if no external scorer provided
        if score_fn is None:
            score_proj = nn.Linear(D, 1, device=device)
            score_fn = lambda s: score_proj(s.mean(dim=1)).squeeze(-1)

        # Initialize beams: list of (state, score)
        current_beams = [x]
        current_scores = [score_fn(x)]
        all_depth_scores = []
        total_explored = 0

        for depth in range(self.max_depth):
            candidates = []
            candidate_scores = []

            for beam in current_beams:
                # Generate diverse branches
                base = self.branch_net(beam)
                for head in self.branch_heads:
                    branch = self.norm(beam + head(base))
                    candidates.append(branch)
                    candidate_scores.append(score_fn(branch))
                    total_explored += 1

            # Stack and select top-k
            all_states = torch.stack(candidates, dim=0)   # (num_cands, B, T, D)
            all_scores_t = torch.stack(candidate_scores, dim=0)  # (num_cands, B)

            # Per-batch top-k selection
            all_scores_t = all_scores_t.t()  # (B, num_cands)
            _, top_indices = all_scores_t.topk(
                min(self.beam_width, all_scores_t.size(1)), dim=1
            )

            current_beams = []
            current_scores = []
            for b in range(B):
                batch_beams = []
                for idx in top_indices[b]:
                    batch_beams.append(all_states[idx, b:b+1])
                current_beams = [torch.cat([
                    all_states[top_indices[b][k], b:b+1]
                    for b in range(B)
                ], dim=0) for k in range(top_indices.size(1))]
                break  # batched selection done

            current_scores = [score_fn(beam) for beam in current_beams]
            all_depth_scores.append(
                torch.stack(current_scores, dim=0).max(dim=0).values
            )

        # Select best beam
        final_scores = torch.stack([score_fn(b) for b in current_beams], dim=0)
        best_idx = final_scores.argmax(dim=0)  # (B,)

        # Gather best states
        stacked = torch.stack(current_beams, dim=0)  # (num_beams, B, T, D)
        best_state = stacked[best_idx, torch.arange(B)].unsqueeze(0).squeeze(0)

        return TreeSearchResult(
            best_state=best_state,
            best_score=final_scores.max(dim=0).values,
            all_scores=all_depth_scores,
            num_candidates_explored=total_explored,
        )
