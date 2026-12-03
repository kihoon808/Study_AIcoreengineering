"""Tokenizers for comparing Korean segmentation strategies on NSMC."""

from __future__ import annotations

import re
from typing import Protocol

TOKENIZER_NAMES = ("whitespace", "char_bigram", "kiwi_morph")


class BaseTokenizer(Protocol):
    name: str

    def tokenize(self, text: str) -> list[str]: ...

    def tokenize_batch(self, texts: list[str]) -> list[list[str]]: ...


class WhitespaceTokenizer:
    """Baseline tokenizer identical to Part 1 (`str.strip().split()`)."""

    name = "whitespace"

    def tokenize(self, text: str) -> list[str]:
        return str(text).strip().split()

    def tokenize_batch(self, texts: list[str]) -> list[list[str]]:
        return [self.tokenize(t) for t in texts]


class CharBigramTokenizer:
    """Dependency-free subword tokenizer using unigrams and character bigrams."""

    name = "char_bigram"
    _ws_re = re.compile(r"\s+")

    def tokenize(self, text: str) -> list[str]:
        cleaned = self._ws_re.sub(" ", str(text).strip())
        if not cleaned:
            return []
        # Include single characters (excluding raw spaces) and adjacent bigrams
        chars = [ch for ch in cleaned if ch != " "]
        bigrams = [cleaned[i : i + 2] for i in range(len(cleaned) - 1) if " " not in cleaned[i : i + 2]]
        return chars + bigrams

    def tokenize_batch(self, texts: list[str]) -> list[list[str]]:
        return [self.tokenize(t) for t in texts]


class KiwiMorphTokenizer:
    """Korean morpheme tokenizer powered by kiwipiepy."""

    name = "kiwi_morph"

    def __init__(self, num_workers: int = 4) -> None:
        from kiwipiepy import Kiwi

        self._num_workers = num_workers
        self._kiwi = Kiwi(num_workers=num_workers)

    def tokenize(self, text: str) -> list[str]:
        cleaned = str(text).strip()
        if not cleaned:
            return []
        return [f"{tok.form}/{tok.tag}" for tok in self._kiwi.tokenize(cleaned)]

    def tokenize_batch(self, texts: list[str]) -> list[list[str]]:
        cleaned = [str(t).strip() for t in texts]
        if self._num_workers < 1:
            return [self.tokenize(t) for t in cleaned]
        results: list[list[str]] = []
        # Kiwi.tokenize accepts an iterable and runs batched multi-threaded C++ inference
        for tokens in self._kiwi.tokenize(cleaned):
            results.append([f"{tok.form}/{tok.tag}" for tok in tokens])
        return results


def get_tokenizer(name: str, num_workers: int = 4) -> BaseTokenizer:
    """Factory returning a configured tokenizer instance by name."""
    if name == "whitespace":
        return WhitespaceTokenizer()
    if name == "char_bigram":
        return CharBigramTokenizer()
    if name == "kiwi_morph":
        return KiwiMorphTokenizer(num_workers=num_workers)
    raise ValueError(f"Unsupported tokenizer '{name}'. Choose from {TOKENIZER_NAMES}.")
