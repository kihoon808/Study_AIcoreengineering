"""Vocabulary, OOV diagnostics, Dataset, and dynamic batch collation."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import torch
from torch.utils.data import Dataset

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1


class Vocabulary:
    """Token-to-ID mapping constructed strictly from training tokens."""

    def __init__(self, max_size: int = 30000, min_freq: int = 2) -> None:
        self.max_size = max_size
        self.min_freq = min_freq
        self.itos: list[str] = [PAD_TOKEN, UNK_TOKEN]
        self.stoi: dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}

    def build(self, token_lists: Iterable[Sequence[str]]) -> "Vocabulary":
        counts: Counter[str] = Counter()
        for tokens in token_lists:
            counts.update(tokens)

        self.itos = [PAD_TOKEN, UNK_TOKEN]
        for token, freq in counts.most_common():
            if freq < self.min_freq:
                continue
            if len(self.itos) >= self.max_size:
                break
            self.itos.append(token)
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}
        return self

    def encode(self, tokens: Sequence[str], max_length: int) -> list[int]:
        ids = [self.stoi.get(tok, UNK_IDX) for tok in tokens[:max_length]]
        return ids if ids else [UNK_IDX]

    def to_dict(self) -> dict:
        return {
            "max_size": self.max_size,
            "min_freq": self.min_freq,
            "itos": self.itos,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "Vocabulary":
        vocab = cls(max_size=payload["max_size"], min_freq=payload["min_freq"])
        vocab.itos = list(payload["itos"])
        vocab.stoi = {tok: idx for idx, tok in enumerate(vocab.itos)}
        return vocab


def compute_oov_stats(
    vocab: Vocabulary,
    token_lists: Sequence[Sequence[str]],
    max_length: int,
) -> dict[str, float]:
    """Measure OOV (<unk>) rate, sequence length, and truncation rate."""
    total_tokens = 0
    unk_tokens = 0
    truncated_docs = 0
    empty_docs = 0

    for tokens in token_lists:
        if not tokens:
            empty_docs += 1
        if len(tokens) > max_length:
            truncated_docs += 1
        clipped = tokens[:max_length]
        total_tokens += len(clipped)
        for tok in clipped:
            if vocab.stoi.get(tok, UNK_IDX) == UNK_IDX:
                unk_tokens += 1

    num_docs = max(len(token_lists), 1)
    return {
        "vocab_size": len(vocab.itos),
        "total_tokens": total_tokens,
        "unk_tokens": unk_tokens,
        "oov_rate": unk_tokens / max(total_tokens, 1),
        "truncation_rate": truncated_docs / num_docs,
        "empty_docs": empty_docs,
        "avg_tokens_per_doc": total_tokens / num_docs,
    }


class EncodedTextDataset(Dataset):
    """Pre-encoded dataset storing token ID lists and binary/multi-class labels."""

    def __init__(self, sequences: Sequence[list[int]], labels: Sequence[int]) -> None:
        if len(sequences) != len(labels):
            raise ValueError("sequences and labels must have the same length.")
        self.sequences = sequences
        self.labels = [int(y) for y in labels]

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.tensor(self.sequences[idx], dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def collate_batch(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length sequences dynamically to batch max length."""
    lengths = torch.tensor([max(1, len(x)) for x, _ in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = torch.full((len(batch), max_len), PAD_IDX, dtype=torch.long)
    labels = torch.stack([y for _, y in batch])
    for row_idx, (seq, _) in enumerate(batch):
        if len(seq) > 0:
            padded[row_idx, : len(seq)] = seq
        else:
            padded[row_idx, 0] = UNK_IDX
    return padded, lengths, labels


class FastSequenceLoader:
    """Zero-copy tensor batch iterator replacing per-sample DataLoader collation."""

    def __init__(
        self,
        dataset: EncodedTextDataset,
        batch_size: int,
        shuffle: bool = False,
        max_length: int = 64,
    ) -> None:
        self.batch_size = batch_size
        self.shuffle = shuffle
        n = len(dataset.sequences)
        self.lengths = torch.tensor(
            [max(1, min(len(seq), max_length)) for seq in dataset.sequences],
            dtype=torch.long,
        )
        effective_max = int(self.lengths.max().item()) if n > 0 else 1
        self.padded = torch.full((n, effective_max), PAD_IDX, dtype=torch.long)
        for i, seq in enumerate(dataset.sequences):
            if seq:
                clipped = seq[:effective_max]
                self.padded[i, : len(clipped)] = torch.tensor(clipped, dtype=torch.long)
            else:
                self.padded[i, 0] = UNK_IDX
        self.labels = torch.tensor(dataset.labels, dtype=torch.long)

    def __len__(self) -> int:
        return (len(self.labels) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.labels)
        perm = torch.randperm(n) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            idx = perm[start : start + self.batch_size]
            blen = self.lengths[idx]
            bmax = int(blen.max().item())
            yield self.padded[idx, :bmax], blen, self.labels[idx]

