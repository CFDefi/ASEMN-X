"""Tokenizer wrapper — unifies tiktoken and sentencepiece behind a single API.

Provides encode/decode with special token handling and vocabulary access
for integration with ASEMN-X's ModalityEncoder.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Optional


class TokenizerWrapper(ABC):
    """Unified tokenizer interface."""

    @abstractmethod
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ...

    @abstractmethod
    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        ...

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        ...

    @property
    @abstractmethod
    def bos_id(self) -> int:
        ...

    @property
    @abstractmethod
    def eos_id(self) -> int:
        ...

    @property
    @abstractmethod
    def pad_id(self) -> int:
        ...


class TiktokenWrapper(TokenizerWrapper):
    """Wrapper around tiktoken (GPT-4 / cl100k_base)."""

    def __init__(self, encoding_name: str = "cl100k_base"):
        try:
            import tiktoken
        except ImportError:
            raise ImportError("Install tiktoken: pip install tiktoken")
        self._enc = tiktoken.get_encoding(encoding_name)
        # Reserve special tokens at the end of the vocabulary
        self._bos = self._enc.n_vocab
        self._eos = self._enc.n_vocab + 1
        self._pad = self._enc.n_vocab + 2
        self._total_vocab = self._enc.n_vocab + 3

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self._enc.encode(text, disallowed_special=())
        if add_bos:
            ids = [self._bos] + ids
        if add_eos:
            ids = ids + [self._eos]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        if skip_special:
            ids = [i for i in ids if i < self._enc.n_vocab]
        return self._enc.decode(ids)

    @property
    def vocab_size(self) -> int:
        return self._total_vocab

    @property
    def bos_id(self) -> int:
        return self._bos

    @property
    def eos_id(self) -> int:
        return self._eos

    @property
    def pad_id(self) -> int:
        return self._pad


class SentencePieceWrapper(TokenizerWrapper):
    """Wrapper around sentencepiece models (Llama-style)."""

    def __init__(self, model_path: str):
        try:
            import sentencepiece as spm
        except ImportError:
            raise ImportError("Install sentencepiece: pip install sentencepiece")
        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(model_path)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self._sp.Encode(text)
        if add_bos:
            ids = [self._sp.bos_id()] + ids
        if add_eos:
            ids = ids + [self._sp.eos_id()]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return self._sp.Decode(ids)

    @property
    def vocab_size(self) -> int:
        return self._sp.GetPieceSize()

    @property
    def bos_id(self) -> int:
        return self._sp.bos_id()

    @property
    def eos_id(self) -> int:
        return self._sp.eos_id()

    @property
    def pad_id(self) -> int:
        return self._sp.pad_id() if self._sp.pad_id() >= 0 else self.eos_id


class SimpleCharTokenizer(TokenizerWrapper):
    """Fallback character-level tokenizer for testing without external deps."""

    def __init__(self, vocab_size: int = 256):
        self._vocab_size = vocab_size
        self._bos = vocab_size - 3
        self._eos = vocab_size - 2
        self._pad = vocab_size - 1

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [min(ord(c), self._bos - 1) for c in text]
        if add_bos:
            ids = [self._bos] + ids
        if add_eos:
            ids = ids + [self._eos]
        return ids

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        if skip_special:
            ids = [i for i in ids if i < self._bos]
        return "".join(chr(i) for i in ids)

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def bos_id(self) -> int:
        return self._bos

    @property
    def eos_id(self) -> int:
        return self._eos

    @property
    def pad_id(self) -> int:
        return self._pad


def create_tokenizer(
    backend: str = "simple",
    model_path: Optional[str] = None,
    encoding_name: str = "cl100k_base",
    vocab_size: int = 256,
) -> TokenizerWrapper:
    """Factory: create a tokenizer by backend name.

    Args:
        backend: "tiktoken", "sentencepiece", or "simple"
        model_path: path to sentencepiece .model file
        encoding_name: tiktoken encoding name
        vocab_size: vocab size for simple tokenizer

    Returns:
        TokenizerWrapper instance
    """
    if backend == "tiktoken":
        return TiktokenWrapper(encoding_name)
    elif backend == "sentencepiece":
        if model_path is None:
            raise ValueError("model_path required for sentencepiece backend")
        return SentencePieceWrapper(model_path)
    elif backend == "simple":
        return SimpleCharTokenizer(vocab_size)
    else:
        raise ValueError(f"Unknown tokenizer backend: {backend}")
