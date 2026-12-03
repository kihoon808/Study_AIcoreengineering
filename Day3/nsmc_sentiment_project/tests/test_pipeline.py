"""Unit tests for NSMC tokenizers, vocabulary, batching, model, and training engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.data import (
    PAD_IDX,
    UNK_IDX,
    EncodedTextDataset,
    Vocabulary,
    collate_batch,
    compute_oov_stats,
)
from src.engine import run_epoch
from src.model import LSTMClassifier
from src.tokenizer import get_tokenizer


class TestTokenizers(unittest.TestCase):
    def test_whitespace_and_char_bigram(self) -> None:
        ws = get_tokenizer("whitespace")
        cb = get_tokenizer("char_bigram")
        self.assertEqual(ws.tokenize("재밌는 영화"), ["재밌는", "영화"])
        self.assertEqual(ws.tokenize("   "), [])
        cb_tokens = cb.tokenize("재미")
        self.assertEqual(cb_tokens, ["재", "미", "재미"])
        self.assertEqual(cb.tokenize(""), [])

    def test_kiwi_morph_splits_stems_and_endings(self) -> None:
        kiwi = get_tokenizer("kiwi_morph")
        tokens_a = kiwi.tokenize("재밌네요")
        tokens_b = kiwi.tokenize("재밌다")
        self.assertTrue(len(tokens_a) >= 2)
        self.assertTrue(len(tokens_b) >= 2)
        # Shared adjective stem "재밌/VA" despite different endings
        self.assertEqual(tokens_a[0], tokens_b[0])


class TestDataAndVocab(unittest.TestCase):
    def test_vocab_train_only_and_oov_stats(self) -> None:
        train_toks = [["좋", "영화"], ["좋", "연기"], ["별로"]]
        vocab = Vocabulary(max_size=10, min_freq=2).build(train_toks)
        self.assertIn("좋", vocab.stoi)
        self.assertNotIn("별로", vocab.stoi)
        stats = compute_oov_stats(vocab, [["좋", "신조어"]], max_length=5)
        self.assertEqual(stats["total_tokens"], 2)
        self.assertEqual(stats["unk_tokens"], 1)
        self.assertAlmostEqual(stats["oov_rate"], 0.5)

    def test_collate_batch_padding_and_empty(self) -> None:
        ds = EncodedTextDataset([[2, 3, 4], [], [5]], [1, 0, 1])
        padded, lengths, labels = collate_batch([ds[0], ds[1], ds[2]])
        self.assertEqual(tuple(padded.shape), (3, 3))
        self.assertEqual(lengths.tolist(), [3, 1, 1])
        self.assertEqual(labels.tolist(), [1, 0, 1])
        self.assertEqual(int(padded[1, 0].item()), UNK_IDX)
        self.assertEqual(int(padded[2, 1].item()), PAD_IDX)


class TestModelAndEngine(unittest.TestCase):
    def test_lstm_and_bilstm_forward_shapes(self) -> None:
        input_ids = torch.tensor([[2, 3, 4], [5, 0, 0]], dtype=torch.long)
        lengths = torch.tensor([3, 1], dtype=torch.long)
        for bidir in (False, True):
            model = LSTMClassifier(vocab_size=20, num_classes=2, hidden_dim=16, bidirectional=bidir)
            logits = model(input_ids, lengths)
            self.assertEqual(tuple(logits.shape), (2, 2))

    def test_sample_weighted_loss_engine(self) -> None:
        ds = EncodedTextDataset([[2, 3], [4, 5], [2, 4], [3, 5]], [0, 1, 0, 1])
        loader = DataLoader(ds, batch_size=3, collate_fn=collate_batch)
        model = LSTMClassifier(vocab_size=10, num_classes=2, embedding_dim=8, hidden_dim=8)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        metrics = run_epoch(model, loader, torch.nn.CrossEntropyLoss(), optimizer, torch.device("cpu"))
        self.assertIn("loss", metrics)
        self.assertIn("accuracy", metrics)
        self.assertIn("macro_f1", metrics)
        self.assertGreaterEqual(metrics["loss"], 0.0)


if __name__ == "__main__":
    unittest.main()
