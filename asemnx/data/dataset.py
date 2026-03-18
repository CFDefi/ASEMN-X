"""ASEMNXDataset — streaming dataset with HuggingFace integration and sequence packing.

Supports:
  - HuggingFace datasets (streaming or local)
  - Raw text files / directories
  - Sequence packing (multiple short sequences → one sample)
  - Pre-tokenized binary files (np.memmap)
"""

from __future__ import annotations

import os
import torch
from torch.utils.data import Dataset, IterableDataset
from typing import Optional, Iterator
from pathlib import Path

from .tokenizer_wrapper import TokenizerWrapper, SimpleCharTokenizer


class ASEMNXDataset(IterableDataset):
    """Streaming dataset that tokenizes and packs sequences.

    Args:
        tokenizer: TokenizerWrapper instance
        max_seq_len: maximum sequence length (tokens)
        source: HuggingFace dataset name, or path to text file/dir
        split: dataset split ("train", "validation", "test")
        packing: if True, pack multiple short sequences into one sample
        text_column: column name containing text in HuggingFace dataset
    """

    def __init__(
        self,
        tokenizer: TokenizerWrapper,
        max_seq_len: int = 2048,
        source: str = "synthetic",
        split: str = "train",
        packing: bool = True,
        text_column: str = "text",
    ):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.source = source
        self.split = split
        self.packing = packing
        self.text_column = text_column

    def _iter_raw_tokens(self) -> Iterator[list[int]]:
        """Iterate over tokenized documents from the source."""
        if self.source == "synthetic":
            yield from self._synthetic_source()
        elif os.path.isfile(self.source):
            yield from self._file_source(self.source)
        elif os.path.isdir(self.source):
            yield from self._directory_source(self.source)
        else:
            yield from self._huggingface_source()

    def _synthetic_source(self) -> Iterator[list[int]]:
        """Generate synthetic random data for testing."""
        import random
        vocab = self.tokenizer.vocab_size
        while True:
            length = random.randint(32, self.max_seq_len * 2)
            yield [random.randint(0, vocab - 4) for _ in range(length)]

    def _file_source(self, path: str) -> Iterator[list[int]]:
        """Read from a single text file, one document per line."""
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield self.tokenizer.encode(line, add_bos=True, add_eos=True)

    def _directory_source(self, path: str) -> Iterator[list[int]]:
        """Read from all .txt files in a directory."""
        for fname in sorted(os.listdir(path)):
            if fname.endswith(".txt"):
                yield from self._file_source(os.path.join(path, fname))

    def _huggingface_source(self) -> Iterator[list[int]]:
        """Stream from a HuggingFace dataset."""
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError("Install datasets: pip install datasets")

        ds = load_dataset(self.source, split=self.split, streaming=True)
        for example in ds:
            text = example.get(self.text_column, "")
            if text:
                yield self.tokenizer.encode(text, add_bos=True, add_eos=True)

    def _pack_sequences(self, token_iter: Iterator[list[int]]) -> Iterator[dict]:
        """Pack multiple sequences into fixed-length chunks.

        Concatenates documents with EOS separators, then slices into
        (max_seq_len,) chunks. No padding needed.
        """
        buffer = []
        for tokens in token_iter:
            buffer.extend(tokens)
            while len(buffer) >= self.max_seq_len + 1:
                chunk = buffer[:self.max_seq_len + 1]
                buffer = buffer[self.max_seq_len:]
                input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
                labels = torch.tensor(chunk[1:], dtype=torch.long)
                yield {"input_ids": input_ids, "labels": labels}

    def _no_pack_sequences(self, token_iter: Iterator[list[int]]) -> Iterator[dict]:
        """Each document is its own sample, truncated/padded to max_seq_len."""
        pad_id = self.tokenizer.pad_id
        for tokens in token_iter:
            if len(tokens) > self.max_seq_len + 1:
                tokens = tokens[:self.max_seq_len + 1]
            elif len(tokens) < self.max_seq_len + 1:
                tokens = tokens + [pad_id] * (self.max_seq_len + 1 - len(tokens))

            input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
            labels = torch.tensor(tokens[1:], dtype=torch.long)
            # Mask padding in labels
            labels[labels == pad_id] = -100
            yield {"input_ids": input_ids, "labels": labels}

    def __iter__(self) -> Iterator[dict]:
        token_iter = self._iter_raw_tokens()
        if self.packing:
            yield from self._pack_sequences(token_iter)
        else:
            yield from self._no_pack_sequences(token_iter)


class PreTokenizedDataset(Dataset):
    """Memory-mapped pre-tokenized binary dataset.

    Expected format: flat binary file of uint16 token IDs.
    Created by running tokenizer on full corpus and saving as numpy memmap.

    Args:
        path: path to .bin file (uint16)
        max_seq_len: sequence length for each sample
    """

    def __init__(self, path: str, max_seq_len: int = 2048):
        import numpy as np
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.max_seq_len = max_seq_len
        self.num_samples = len(self.data) // (max_seq_len + 1)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        start = idx * (self.max_seq_len + 1)
        chunk = self.data[start:start + self.max_seq_len + 1].astype(int)
        return {
            "input_ids": torch.tensor(chunk[:-1], dtype=torch.long),
            "labels": torch.tensor(chunk[1:], dtype=torch.long),
        }
