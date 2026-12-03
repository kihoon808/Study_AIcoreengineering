"""Training and evaluation engine with sample-weighted loss and early stopping."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader


def set_seed(seed: int) -> None:
    """Fix CPU, NumPy, and CUDA RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    grad_clip: float = 1.0,
    return_outputs: bool = False,
) -> dict[str, Any]:
    """Run one training or evaluation epoch using exact sample-weighted loss."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_samples = 0
    preds_all: list[int] = []
    targets_all: list[int] = []
    probs_all: list[float] = []

    with torch.set_grad_enabled(is_train):
        for input_ids, lengths, labels in loader:
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=-1)
            preds_all.extend(preds.detach().cpu().tolist())
            targets_all.extend(labels.detach().cpu().tolist())

            if return_outputs:
                pos_probs = torch.softmax(logits, dim=-1)[:, 1]
                probs_all.extend(pos_probs.detach().cpu().tolist())

    result: dict[str, Any] = {
        "loss": total_loss / max(total_samples, 1),
        "accuracy": float(accuracy_score(targets_all, preds_all)),
        "macro_f1": float(f1_score(targets_all, preds_all, average="macro", zero_division=0)),
    }
    if return_outputs:
        result["preds"] = preds_all
        result["targets"] = targets_all
        result["pos_probs"] = probs_all
    return result


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    grad_clip: float,
    patience: int,
    device: torch.device,
    save_path: Path,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train with AdamW, Macro-F1 checkpointing, and Early Stopping."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_epoch = 0
    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_val_loss = float("inf")
    no_improve = 0
    history: list[dict[str, float]] = []

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fit_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        ep_start = time.perf_counter()
        tr_metrics = run_epoch(model, train_loader, criterion, optimizer, device, grad_clip=grad_clip)
        va_metrics = run_epoch(model, valid_loader, criterion, None, device, grad_clip=grad_clip)
        ep_sec = time.perf_counter() - ep_start

        history.append(
            {
                "epoch": ep,
                "train_loss": tr_metrics["loss"],
                "train_acc": tr_metrics["accuracy"],
                "train_f1": tr_metrics["macro_f1"],
                "val_loss": va_metrics["loss"],
                "val_acc": va_metrics["accuracy"],
                "val_f1": va_metrics["macro_f1"],
                "epoch_sec": ep_sec,
            }
        )
        print(
            f"  epoch {ep}/{epochs}: train_loss={tr_metrics['loss']:.4f}, "
            f"val_loss={va_metrics['loss']:.4f}, val_f1={va_metrics['macro_f1']:.4f} ({ep_sec:.1f}s)",
            flush=True,
        )

        if va_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = va_metrics["macro_f1"]
            best_val_acc = va_metrics["accuracy"]
            best_val_loss = va_metrics["loss"]
            best_epoch = ep
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "meta": extra_meta or {},
                },
                save_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    total_sec = time.perf_counter() - fit_start
    peak_gpu_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "best_epoch": best_epoch,
        "stopped_epoch": len(history),
        "best_val_f1": best_val_f1,
        "best_val_acc": best_val_acc,
        "best_val_loss": best_val_loss,
        "total_time_sec": total_sec,
        "avg_epoch_time_sec": sum(h["epoch_sec"] for h in history) / max(len(history), 1),
        "peak_gpu_mb": peak_gpu_mb,
        "history": history,
    }
