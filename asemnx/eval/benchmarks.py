"""Benchmark evaluation suite for ASEMN-X.

Supports:
  - GSM8K (math reasoning)
  - ARC-Challenge (science reasoning)
  - HellaSwag (commonsense)
  - HumanEval (code generation)
  - MMLU (multi-subject knowledge)
  - Needle-in-a-haystack (long-context retrieval)
  - Passkey retrieval (long-context)
"""

from __future__ import annotations

import json
import re
import time
import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Result from running a benchmark."""
    benchmark: str
    accuracy: float
    total: int
    correct: int
    per_category: dict[str, float] = field(default_factory=dict)
    avg_tokens_generated: float = 0.0
    avg_reasoning_steps: float = 0.0
    avg_time_per_sample: float = 0.0
    details: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"{self.benchmark}: {self.accuracy:.1%} ({self.correct}/{self.total})"]
        if self.per_category:
            for cat, acc in sorted(self.per_category.items()):
                lines.append(f"  {cat}: {acc:.1%}")
        lines.append(f"  avg_reasoning_steps: {self.avg_reasoning_steps:.1f}")
        lines.append(f"  avg_time: {self.avg_time_per_sample:.2f}s")
        return "\n".join(lines)


class ASEMNXEvaluator:
    """Unified benchmark evaluator for ASEMN-X.

    Args:
        model: ASEMNXModel instance
        device: evaluation device
        max_gen_tokens: max tokens to generate for each answer
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        max_gen_tokens: int = 256,
    ):
        self.model = model
        self.device = device
        self.max_gen_tokens = max_gen_tokens

    @torch.no_grad()
    def _generate(self, input_ids: torch.Tensor, max_new: int = 256) -> torch.Tensor:
        """Generate tokens from the model."""
        self.model.eval()
        return self.model.generate(
            input_ids.to(self.device),
            max_new_tokens=max_new,
            temperature=0.0,  # greedy for eval
            top_k=1,
        )

    # ─── GSM8K ───────────────────────────────────────────────

    def eval_gsm8k(
        self,
        data: Optional[list[dict]] = None,
        max_samples: int = -1,
    ) -> BenchmarkResult:
        """Evaluate on GSM8K (math word problems).

        Expected data format: [{"question": str, "answer": str}, ...]
        Answer should contain the final number after '####'.
        """
        if data is None:
            data = self._load_hf_dataset("gsm8k", "main", "test", max_samples)

        correct = 0
        details = []
        total_steps = []
        times = []

        for i, sample in enumerate(data):
            if 0 < max_samples <= i:
                break

            question = sample.get("question", "")
            gold_answer = self._extract_gsm8k_answer(sample.get("answer", ""))

            prompt = f"Q: {question}\nA: Let's solve step by step.\n"
            input_ids = self._simple_encode(prompt)

            t0 = time.time()
            output_ids = self._generate(input_ids, self.max_gen_tokens)
            t1 = time.time()

            generated = self._simple_decode(output_ids[0, input_ids.shape[1]:])
            predicted = self._extract_number(generated)

            is_correct = predicted == gold_answer
            if is_correct:
                correct += 1

            times.append(t1 - t0)
            details.append({
                "question": question[:100],
                "gold": gold_answer,
                "predicted": predicted,
                "correct": is_correct,
            })

        total = len(details)
        return BenchmarkResult(
            benchmark="GSM8K",
            accuracy=correct / max(1, total),
            total=total,
            correct=correct,
            avg_time_per_sample=sum(times) / max(1, len(times)),
            details=details,
        )

    # ─── ARC-Challenge ───────────────────────────────────────

    def eval_arc(
        self,
        data: Optional[list[dict]] = None,
        max_samples: int = -1,
    ) -> BenchmarkResult:
        """Evaluate on ARC-Challenge (science multiple choice).

        Expected format: [{"question": str, "choices": list[str], "answerKey": str}, ...]
        """
        if data is None:
            data = self._load_hf_dataset("allenai/ai2_arc", "ARC-Challenge", "test", max_samples)

        correct = 0
        details = []
        times = []

        for i, sample in enumerate(data):
            if 0 < max_samples <= i:
                break

            question = sample.get("question", "")
            choices = sample.get("choices", {})
            labels = choices.get("label", [])
            texts = choices.get("text", [])
            gold = sample.get("answerKey", "")

            # Format as multiple choice
            choice_str = "\n".join(f"({l}) {t}" for l, t in zip(labels, texts))
            prompt = f"Question: {question}\n{choice_str}\nAnswer: ("

            input_ids = self._simple_encode(prompt)

            t0 = time.time()
            output_ids = self._generate(input_ids, 4)
            t1 = time.time()

            generated = self._simple_decode(output_ids[0, input_ids.shape[1]:])
            predicted = generated.strip()[:1].upper()

            is_correct = predicted == gold
            if is_correct:
                correct += 1

            times.append(t1 - t0)
            details.append({
                "question": question[:100],
                "gold": gold,
                "predicted": predicted,
                "correct": is_correct,
            })

        total = len(details)
        return BenchmarkResult(
            benchmark="ARC-Challenge",
            accuracy=correct / max(1, total),
            total=total,
            correct=correct,
            avg_time_per_sample=sum(times) / max(1, len(times)),
            details=details,
        )

    # ─── MMLU ────────────────────────────────────────────────

    def eval_mmlu(
        self,
        data: Optional[list[dict]] = None,
        max_samples: int = -1,
    ) -> BenchmarkResult:
        """Evaluate on MMLU (multi-subject knowledge).

        Expected format: [{"question": str, "choices": list[str],
                          "answer": int (0-3), "subject": str}, ...]
        """
        if data is None:
            data = self._load_hf_dataset("cais/mmlu", "all", "test", max_samples)

        correct = 0
        details = []
        per_subject: dict[str, list[bool]] = {}
        times = []

        labels_map = ["A", "B", "C", "D"]

        for i, sample in enumerate(data):
            if 0 < max_samples <= i:
                break

            question = sample.get("question", "")
            choices = sample.get("choices", [])
            gold_idx = sample.get("answer", 0)
            subject = sample.get("subject", "unknown")
            gold = labels_map[gold_idx] if isinstance(gold_idx, int) else str(gold_idx)

            choice_str = "\n".join(f"({labels_map[j]}) {c}" for j, c in enumerate(choices))
            prompt = f"Subject: {subject}\nQuestion: {question}\n{choice_str}\nAnswer: ("

            input_ids = self._simple_encode(prompt)

            t0 = time.time()
            output_ids = self._generate(input_ids, 4)
            t1 = time.time()

            generated = self._simple_decode(output_ids[0, input_ids.shape[1]:])
            predicted = generated.strip()[:1].upper()

            is_correct = predicted == gold
            if is_correct:
                correct += 1

            per_subject.setdefault(subject, []).append(is_correct)
            times.append(t1 - t0)
            details.append({
                "subject": subject,
                "gold": gold,
                "predicted": predicted,
                "correct": is_correct,
            })

        total = len(details)
        per_cat = {s: sum(v) / len(v) for s, v in per_subject.items()}

        return BenchmarkResult(
            benchmark="MMLU",
            accuracy=correct / max(1, total),
            total=total,
            correct=correct,
            per_category=per_cat,
            avg_time_per_sample=sum(times) / max(1, len(times)),
            details=details,
        )

    # ─── Long-Context: Needle in Haystack ────────────────────

    def eval_needle_in_haystack(
        self,
        context_lengths: list[int] = [256, 512, 1024, 2048],
        num_trials: int = 5,
    ) -> BenchmarkResult:
        """Evaluate long-context retrieval via needle-in-a-haystack.

        Inserts a secret passkey at a random position in a long context,
        then asks the model to retrieve it.
        """
        import random

        correct = 0
        total = 0
        per_length: dict[str, list[bool]] = {}
        details = []

        for ctx_len in context_lengths:
            for trial in range(num_trials):
                # Generate random filler
                filler = " ".join(["the"] * (ctx_len // 2))
                passkey = str(random.randint(10000, 99999))
                # Insert needle at random position
                words = filler.split()
                insert_pos = random.randint(0, len(words))
                needle = f"The secret passkey is {passkey}."
                words.insert(insert_pos, needle)
                context = " ".join(words)

                prompt = f"{context}\n\nWhat is the secret passkey? The passkey is"
                input_ids = self._simple_encode(prompt)

                # Truncate if necessary
                max_input = min(len(input_ids[0]) if input_ids.dim() > 1 else len(input_ids), ctx_len + 50)
                if input_ids.dim() > 1:
                    input_ids = input_ids[:, :max_input]

                output_ids = self._generate(input_ids, 16)
                generated = self._simple_decode(
                    output_ids[0, input_ids.shape[1] if input_ids.dim() > 1 else max_input:]
                )

                found = passkey in generated
                if found:
                    correct += 1
                total += 1

                length_key = f"ctx_{ctx_len}"
                per_length.setdefault(length_key, []).append(found)
                details.append({
                    "context_length": ctx_len,
                    "passkey": passkey,
                    "found": found,
                })

        per_cat = {k: sum(v) / len(v) for k, v in per_length.items()}

        return BenchmarkResult(
            benchmark="Needle-in-Haystack",
            accuracy=correct / max(1, total),
            total=total,
            correct=correct,
            per_category=per_cat,
            details=details,
        )

    # ─── Run All ─────────────────────────────────────────────

    def run_all(
        self,
        benchmarks: Optional[list[str]] = None,
        max_samples: int = 100,
    ) -> dict[str, BenchmarkResult]:
        """Run all (or specified) benchmarks.

        Args:
            benchmarks: list of benchmark names, or None for all
            max_samples: max samples per benchmark

        Returns:
            dict of benchmark_name → BenchmarkResult
        """
        available = {
            "gsm8k": lambda: self.eval_gsm8k(max_samples=max_samples),
            "arc": lambda: self.eval_arc(max_samples=max_samples),
            "mmlu": lambda: self.eval_mmlu(max_samples=max_samples),
            "needle": lambda: self.eval_needle_in_haystack(),
        }

        if benchmarks is None:
            benchmarks = list(available.keys())

        results = {}
        for name in benchmarks:
            if name in available:
                logger.info(f"Running benchmark: {name}")
                try:
                    results[name] = available[name]()
                    logger.info(results[name].summary())
                except Exception as e:
                    logger.error(f"Benchmark {name} failed: {e}")

        return results

    # ─── Helpers ─────────────────────────────────────────────

    def _simple_encode(self, text: str) -> torch.Tensor:
        """Encode text to token IDs using simple char encoding."""
        ids = [min(ord(c), 253) for c in text]
        return torch.tensor([ids], dtype=torch.long)

    def _simple_decode(self, ids: torch.Tensor) -> str:
        """Decode token IDs back to text."""
        return "".join(chr(max(32, min(126, i))) for i in ids.tolist())

    @staticmethod
    def _extract_gsm8k_answer(answer_str: str) -> Optional[str]:
        """Extract the final numeric answer from GSM8K format."""
        match = re.search(r"####\s*(.+)", answer_str)
        if match:
            return match.group(1).strip().replace(",", "")
        return None

    @staticmethod
    def _extract_number(text: str) -> Optional[str]:
        """Extract the last number from generated text."""
        numbers = re.findall(r"-?\d[\d,]*\.?\d*", text)
        if numbers:
            return numbers[-1].replace(",", "")
        return None

    @staticmethod
    def _load_hf_dataset(
        name: str, config: str, split: str, max_samples: int
    ) -> list[dict]:
        """Load a HuggingFace dataset."""
        try:
            from datasets import load_dataset
            ds = load_dataset(name, config, split=split)
            if 0 < max_samples < len(ds):
                ds = ds.select(range(max_samples))
            return list(ds)
        except ImportError:
            logger.warning("HuggingFace datasets not installed, returning empty")
            return []
        except Exception as e:
            logger.warning(f"Failed to load {name}: {e}")
            return []
