"""CLI inference script using the best NSMC checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.data import UNK_IDX, Vocabulary
from src.model import LSTMClassifier
from src.tokenizer import get_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict NSMC sentiment for an input Korean sentence.")
    parser.add_argument("--text", required=True, help="Input Korean review text.")
    parser.add_argument(
        "--checkpoint",
        default=str(PROJECT_DIR / "artifacts" / "best_nsmc_model.pt"),
        help="Path to saved .pt checkpoint.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(args.checkpoint), map_location=device, weights_only=False)
    meta = ckpt["meta"]

    vocab = Vocabulary.from_dict(meta["vocab"])
    tokenizer = get_tokenizer(meta["tokenizer"])
    tokens = tokenizer.tokenize(args.text)
    ids = vocab.encode(tokens, int(meta["max_length"]))
    oov_count = sum(1 for tok_id in ids if tok_id == UNK_IDX)

    model = LSTMClassifier(**meta["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with torch.no_grad():
        input_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        lengths = torch.tensor([len(ids)], dtype=torch.long, device=device)
        probs = torch.softmax(model(input_tensor, lengths), dim=-1)[0]
        pred_id = int(probs.argmax().item())
        conf = float(probs[pred_id].item())

    print(
        {
            "model": meta["exp_name"],
            "tokenizer": meta["tokenizer"],
            "tokens": tokens,
            "oov_tokens": oov_count,
            "pred_label": meta["label_names"][pred_id],
            "confidence": round(conf, 4),
            "pos_probability": round(float(probs[1].item()), 4),
        }
    )


if __name__ == "__main__":
    main()
