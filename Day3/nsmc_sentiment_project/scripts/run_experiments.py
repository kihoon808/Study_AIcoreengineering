"""Run comparative NSMC NLP experiments (tokenizers, batch size, BiLSTM, error analysis)."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import torch
import yaml
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.data import EncodedTextDataset, FastSequenceLoader, Vocabulary, compute_oov_stats
from src.engine import fit, run_epoch, set_seed
from src.model import LSTMClassifier, count_trainable_params
from src.tokenizer import get_tokenizer

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

LABEL_NAMES = ["부정 (0)", "긍정 (1)"]


@dataclass
class TokenizedBundle:
    vocab: Vocabulary
    train_ds: EncodedTextDataset
    valid_ds: EncodedTextDataset
    test_ds: EncodedTextDataset
    oov_stats: dict[str, Any]


def prepare_tokenized_bundle(
    tokenizer_name: str,
    train_texts: list[str],
    train_labels: list[int],
    valid_texts: list[str],
    valid_labels: list[int],
    test_texts: list[str],
    test_labels: list[int],
    *,
    max_vocab_size: int,
    min_freq: int,
    max_length: int,
) -> TokenizedBundle:
    t0 = time.perf_counter()
    tokenizer = get_tokenizer(tokenizer_name)
    train_tokens = tokenizer.tokenize_batch(train_texts)
    valid_tokens = tokenizer.tokenize_batch(valid_texts)
    test_tokens = tokenizer.tokenize_batch(test_texts)
    tok_sec = time.perf_counter() - t0

    vocab = Vocabulary(max_size=max_vocab_size, min_freq=min_freq).build(train_tokens)
    train_oov = compute_oov_stats(vocab, train_tokens, max_length=max_length)
    valid_oov = compute_oov_stats(vocab, valid_tokens, max_length=max_length)
    test_oov = compute_oov_stats(vocab, test_tokens, max_length=max_length)

    train_ids = [vocab.encode(toks, max_length) for toks in train_tokens]
    valid_ids = [vocab.encode(toks, max_length) for toks in valid_tokens]
    test_ids = [vocab.encode(toks, max_length) for toks in test_tokens]

    return TokenizedBundle(
        vocab=vocab,
        train_ds=EncodedTextDataset(train_ids, train_labels),
        valid_ds=EncodedTextDataset(valid_ids, valid_labels),
        test_ds=EncodedTextDataset(test_ids, test_labels),
        oov_stats={
            "tokenizer": tokenizer_name,
            "tokenize_sec": round(tok_sec, 2),
            "vocab_size": len(vocab.itos),
            "train_oov_rate": round(train_oov["oov_rate"], 4),
            "valid_oov_rate": round(valid_oov["oov_rate"], 4),
            "test_oov_rate": round(test_oov["oov_rate"], 4),
            "train_avg_tokens": round(train_oov["avg_tokens_per_doc"], 2),
            "test_avg_tokens": round(test_oov["avg_tokens_per_doc"], 2),
            "test_truncation_rate": round(test_oov["truncation_rate"], 4),
        },
    )


def run_experiment(
    exp_name: str,
    stage: str,
    tokenizer_name: str,
    bundle: TokenizedBundle,
    *,
    cfg: dict[str, Any],
    batch_size: int,
    hidden_dim: int,
    num_layers: int,
    bidirectional: bool,
    dropout: float,
    device: torch.device,
    ckpt_dir: Path,
) -> dict[str, Any]:
    set_seed(int(cfg["seed"]))

    max_len = int(cfg["data"]["max_length"])
    train_loader = FastSequenceLoader(bundle.train_ds, batch_size=batch_size, shuffle=True, max_length=max_len)
    valid_loader = FastSequenceLoader(bundle.valid_ds, batch_size=batch_size, shuffle=False, max_length=max_len)
    test_loader = FastSequenceLoader(bundle.test_ds, batch_size=batch_size, shuffle=False, max_length=max_len)

    model_kwargs = {
        "vocab_size": len(bundle.vocab.itos),
        "num_classes": 2,
        "embedding_dim": int(cfg["model"]["embedding_dim"]),
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "bidirectional": bidirectional,
        "dropout": dropout,
    }
    model = LSTMClassifier(**model_kwargs).to(device)
    num_params = count_trainable_params(model)

    save_path = ckpt_dir / f"{exp_name}.pt"
    cache_path = ckpt_dir / f"{exp_name}.json"
    train_cfg = cfg["train"]

    if save_path.exists() and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        ckpt = torch.load(save_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        val_metrics = run_epoch(model, valid_loader, torch.nn.CrossEntropyLoss(), None, device)
        fit_result = {
            "best_epoch": int(cached["best_epoch"]),
            "stopped_epoch": int(cached["stopped_epoch"]),
            "best_val_f1": float(val_metrics["macro_f1"]),
            "best_val_acc": float(val_metrics["accuracy"]),
            "best_val_loss": float(val_metrics["loss"]),
            "total_time_sec": float(cached["total_time_sec"]),
            "avg_epoch_time_sec": float(cached["avg_epoch_time_sec"]),
            "peak_gpu_mb": float(cached["peak_gpu_mb"]),
            "history": cached["history"],
        }
    else:
        fit_result = fit(
            model,
            train_loader,
            valid_loader,
            epochs=int(train_cfg["epochs"]),
            learning_rate=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg["weight_decay"]),
            grad_clip=float(train_cfg["grad_clip"]),
            patience=int(train_cfg["patience"]),
            device=device,
            save_path=save_path,
            extra_meta={
                "exp_name": exp_name,
                "tokenizer": tokenizer_name,
                "max_length": int(cfg["data"]["max_length"]),
                "model_kwargs": model_kwargs,
                "vocab": bundle.vocab.to_dict(),
                "label_names": LABEL_NAMES,
            },
        )
        cache_path.write_text(json.dumps(fit_result, ensure_ascii=False, indent=2), encoding="utf-8")

    ckpt = torch.load(save_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = run_epoch(
        model,
        test_loader,
        torch.nn.CrossEntropyLoss(),
        None,
        device,
        return_outputs=True,
    )

    summary = {
        "exp_name": exp_name,
        "stage": stage,
        "tokenizer": tokenizer_name,
        "batch_size": batch_size,
        "arch": "BiLSTM" if bidirectional else "LSTM",
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "params": num_params,
        "vocab_size": len(bundle.vocab.itos),
        "test_oov_rate": bundle.oov_stats["test_oov_rate"],
        "best_epoch": fit_result["best_epoch"],
        "stopped_epoch": fit_result["stopped_epoch"],
        "avg_epoch_sec": round(fit_result["avg_epoch_time_sec"], 2),
        "total_time_sec": round(fit_result["total_time_sec"], 2),
        "peak_gpu_mb": round(fit_result["peak_gpu_mb"], 1),
        "best_val_loss": round(fit_result["best_val_loss"], 4),
        "best_val_acc": round(fit_result["best_val_acc"], 4),
        "best_val_f1": round(fit_result["best_val_f1"], 4),
        "test_loss": round(test_metrics["loss"], 4),
        "test_acc": round(test_metrics["accuracy"], 4),
        "test_f1": round(test_metrics["macro_f1"], 4),
    }
    print(
        f"[{exp_name}] val_f1={summary['best_val_f1']:.4f} | "
        f"test_acc={summary['test_acc']:.4f} | test_f1={summary['test_f1']:.4f} | "
        f"ep={summary['best_epoch']}/{summary['stopped_epoch']} | "
        f"sec/ep={summary['avg_epoch_sec']:.2f}s | gpu={summary['peak_gpu_mb']:.1f}MB"
    )
    return {
        "summary": summary,
        "history": fit_result["history"],
        "test_outputs": test_metrics,
        "ckpt_path": save_path,
    }


def plot_tokenizer_comparison(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = df["tokenizer"].tolist()
    x = range(len(labels))

    # Left: OOV rate (%)
    oov_pct = (df["test_oov_rate"] * 100).tolist()
    bars0 = axes[0].bar(x, oov_pct, color=["#E07A5F", "#F2CC8F", "#3D405B"])
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(labels)
    axes[0].set_title("토크나이저별 Test OOV(<unk>) 비율 (%)")
    axes[0].set_ylabel("OOV 비율 (%)")
    axes[0].grid(axis="y", alpha=0.25)
    for bar, val in zip(bars0, oov_pct):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.5, f"{val:.2f}%", ha="center", va="bottom", fontsize=9)

    # Right: Test Accuracy & Macro F1
    acc_pct = (df["test_acc"] * 100).tolist()
    f1_pct = (df["test_f1"] * 100).tolist()
    axes[1].bar([i - 0.18 for i in x], acc_pct, width=0.35, label="Test Accuracy (%)", color="#81B29A")
    axes[1].bar([i + 0.18 for i in x], f1_pct, width=0.35, label="Test Macro F1 (%)", color="#3D405B")
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(labels)
    axes[1].set_ylim(max(50, min(acc_pct + f1_pct) - 5), 95)
    axes[1].set_title("토크나이저별 Test 정확도 및 Macro F1 (%)")
    axes[1].set_ylabel("점수 (%)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)
    for i, (a, f) in enumerate(zip(acc_pct, f1_pct)):
        axes[1].text(i - 0.18, a + 0.4, f"{a:.2f}", ha="center", va="bottom", fontsize=8.5)
        axes[1].text(i + 0.18, f + 0.4, f"{f:.2f}", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_batch_size_comparison(
    batch_df: pd.DataFrame,
    histories: dict[str, list[dict[str, float]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    bs_labels = [f"BS={bs}" for bs in batch_df["batch_size"]]
    x = range(len(bs_labels))

    # 1. Epoch time & GPU Memory
    ax_time = axes[0]
    bars = ax_time.bar([i - 0.18 for i in x], batch_df["avg_epoch_sec"], width=0.35, color="#81B29A", label="Epoch당 시간(초)")
    ax_time.set_xticks(list(x))
    ax_time.set_xticklabels(bs_labels)
    ax_time.set_ylabel("Epoch당 소요 시간 (초)")
    ax_time.set_title("Batch Size별 학습 속도 및 GPU 메모리")
    ax_time.grid(axis="y", alpha=0.25)

    ax_mem = ax_time.twinx()
    ax_mem.bar([i + 0.18 for i in x], batch_df["peak_gpu_mb"], width=0.35, color="#E07A5F", label="최대 GPU 메모리(MB)")
    ax_mem.set_ylabel("최대 GPU 메모리 (MB)")
    lines1, labels1 = ax_time.get_legend_handles_labels()
    lines2, labels2 = ax_mem.get_legend_handles_labels()
    ax_time.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

    # 2. Validation Loss curves
    for _, row in batch_df.iterrows():
        hist = pd.DataFrame(histories[row["exp_name"]])
        axes[1].plot(hist["epoch"], hist["val_loss"], marker="o", label=f"BS={int(row['batch_size'])}")
    axes[1].set_title("Batch Size별 Validation Loss 곡선")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    # 3. Validation Macro F1 curves
    for _, row in batch_df.iterrows():
        hist = pd.DataFrame(histories[row["exp_name"]])
        axes[2].plot(hist["epoch"], hist["val_f1"], marker="o", label=f"BS={int(row['batch_size'])} (Test {row['test_f1']:.4f})")
    axes[2].set_title("Batch Size별 Validation Macro F1 곡선")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Validation Macro F1")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_baseline_vs_best_curves(
    baseline_hist: list[dict[str, float]],
    best_hist: list[dict[str, float]],
    best_name: str,
    out_path: Path,
) -> None:
    b_df = pd.DataFrame(baseline_hist)
    m_df = pd.DataFrame(best_hist)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    axes[0].plot(b_df["epoch"], b_df["train_loss"], "--", color="#E07A5F", label="Baseline Train Loss")
    axes[0].plot(b_df["epoch"], b_df["val_loss"], "-o", color="#E07A5F", label="Baseline Val Loss")
    axes[0].plot(m_df["epoch"], m_df["train_loss"], "--", color="#3D405B", label=f"{best_name} Train Loss")
    axes[0].plot(m_df["epoch"], m_df["val_loss"], "-o", color="#3D405B", label=f"{best_name} Val Loss")
    axes[0].set_title("Baseline vs 최적 모델 손실(Loss) 추이")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("CrossEntropy Loss")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    axes[1].plot(b_df["epoch"], b_df["val_f1"], "-o", color="#E07A5F", label="공백 Baseline Val F1")
    axes[1].plot(m_df["epoch"], m_df["val_f1"], "-o", color="#3D405B", label=f"{best_name} Val F1")
    axes[1].set_title("Baseline vs 최적 모델 Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_confusion_matrix(cm, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.0))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(LABEL_NAMES)
    ax.set_yticklabels(LABEL_NAMES)
    ax.set_xlabel("예측 라벨")
    ax.set_ylabel("실제 라벨")
    ax.set_title(title, pad=12, fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = yaml.safe_load((PROJECT_DIR / "configs" / "default.yaml").read_text(encoding="utf-8"))
    proc_dir = PROJECT_DIR / "data" / "processed"
    results_dir = PROJECT_DIR / "outputs" / "results"
    figures_dir = PROJECT_DIR / "outputs" / "figures"
    ckpt_dir = PROJECT_DIR / "artifacts"

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(proc_dir / "train.csv")
    valid_df = pd.read_csv(proc_dir / "valid.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")

    train_texts = train_df["text"].astype(str).tolist()
    train_labels = train_df["label"].astype(int).tolist()
    valid_texts = valid_df["text"].astype(str).tolist()
    valid_labels = valid_df["label"].astype(int).tolist()
    test_texts = test_df["text"].astype(str).tolist()
    test_labels = test_df["label"].astype(int).tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    data_cfg = cfg["data"]
    bundles: dict[str, TokenizedBundle] = {}
    for tok_name in ("whitespace", "char_bigram", "kiwi_morph"):
        bundles[tok_name] = prepare_tokenized_bundle(
            tok_name,
            train_texts,
            train_labels,
            valid_texts,
            valid_labels,
            test_texts,
            test_labels,
            max_vocab_size=int(data_cfg["max_vocab_size"]),
            min_freq=int(data_cfg["min_freq"]),
            max_length=int(data_cfg["max_length"]),
        )

    runs: dict[str, dict[str, Any]] = {}

    # Stage 1: Tokenizer Comparison
    for exp_name, tok_name in (
        ("exp1_ws_lstm", "whitespace"),
        ("exp2_char_bigram_lstm", "char_bigram"),
        ("exp3_kiwi_lstm_bs32", "kiwi_morph"),
    ):
        runs[exp_name] = run_experiment(
            exp_name,
            "1_tokenizer",
            tok_name,
            bundles[tok_name],
            cfg=cfg,
            batch_size=32,
            hidden_dim=128,
            num_layers=1,
            bidirectional=False,
            dropout=0.2,
            device=device,
            ckpt_dir=ckpt_dir,
        )

    # Stage 2: Batch Size Comparison (Kiwi Morph)
    for exp_name, bs in (("exp4_kiwi_lstm_bs16", 16), ("exp5_kiwi_lstm_bs64", 64)):
        runs[exp_name] = run_experiment(
            exp_name,
            "2_batch_size",
            "kiwi_morph",
            bundles["kiwi_morph"],
            cfg=cfg,
            batch_size=bs,
            hidden_dim=128,
            num_layers=1,
            bidirectional=False,
            dropout=0.2,
            device=device,
            ckpt_dir=ckpt_dir,
        )

    # Stage 3: Model Architecture & Regularization Comparison (Kiwi Morph, BS=32)
    arch_specs = (
        ("exp6_kiwi_bilstm_drop02", True, 1, 0.2),
        ("exp7_kiwi_bilstm_drop04", True, 1, 0.4),
        ("exp8_kiwi_bilstm_2layer_drop03", True, 2, 0.3),
    )
    for exp_name, bidir, layers, drop in arch_specs:
        runs[exp_name] = run_experiment(
            exp_name,
            "3_architecture",
            "kiwi_morph",
            bundles["kiwi_morph"],
            cfg=cfg,
            batch_size=32,
            hidden_dim=128,
            num_layers=layers,
            bidirectional=bidir,
            dropout=drop,
            device=device,
            ckpt_dir=ckpt_dir,
        )

    all_df = pd.DataFrame([r["summary"] for r in runs.values()])
    all_df.to_csv(results_dir / "all_experiments.csv", index=False)

    # Stage 1 CSV + Chart
    tok_rows = []
    for exp_name, tok_name in (
        ("exp1_ws_lstm", "whitespace"),
        ("exp2_char_bigram_lstm", "char_bigram"),
        ("exp3_kiwi_lstm_bs32", "kiwi_morph"),
    ):
        row = dict(bundles[tok_name].oov_stats)
        row.update(
            {
                "exp_name": exp_name,
                "best_val_f1": runs[exp_name]["summary"]["best_val_f1"],
                "test_acc": runs[exp_name]["summary"]["test_acc"],
                "test_f1": runs[exp_name]["summary"]["test_f1"],
            }
        )
        tok_rows.append(row)
    tok_df = pd.DataFrame(tok_rows)
    tok_df.to_csv(results_dir / "tokenizer_oov_comparison.csv", index=False)
    plot_tokenizer_comparison(tok_df, figures_dir / "tokenizer_comparison.png")

    # Stage 2 CSV + Chart
    bs_names = ["exp4_kiwi_lstm_bs16", "exp3_kiwi_lstm_bs32", "exp5_kiwi_lstm_bs64"]
    bs_df = pd.DataFrame([runs[n]["summary"] for n in bs_names])
    bs_df.to_csv(results_dir / "batch_size_comparison.csv", index=False)
    plot_batch_size_comparison(
        bs_df,
        {n: runs[n]["history"] for n in bs_names},
        figures_dir / "batch_size_comparison.png",
    )

    # Stage 3 CSV
    arch_names = [
        "exp3_kiwi_lstm_bs32",
        "exp6_kiwi_bilstm_drop02",
        "exp7_kiwi_bilstm_drop04",
        "exp8_kiwi_bilstm_2layer_drop03",
    ]
    arch_df = pd.DataFrame([runs[n]["summary"] for n in arch_names])
    arch_df.to_csv(results_dir / "model_comparison.csv", index=False)

    # Select best model by Validation Macro F1
    best_name = max(runs.keys(), key=lambda k: runs[k]["summary"]["best_val_f1"])
    best_run = runs[best_name]
    best_ckpt = ckpt_dir / "best_nsmc_model.pt"
    best_ckpt.write_bytes(Path(best_run["ckpt_path"]).read_bytes())

    plot_baseline_vs_best_curves(
        runs["exp1_ws_lstm"]["history"],
        best_run["history"],
        best_name,
        figures_dir / "best_model_training_curves.png",
    )

    # Confusion Matrix & Classification Report for Best Model
    test_out = best_run["test_outputs"]
    y_true = test_out["targets"]
    y_pred = test_out["preds"]
    pos_probs = test_out["pos_probs"]

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "metric"})
    report_df.to_csv(results_dir / "best_model_classification_report.csv", index=False)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plot_confusion_matrix(
        cm,
        figures_dir / "confusion_matrix.png",
        f"최적 모델 Test Confusion Matrix\n({best_name})",
    )

    # Error Analysis: top high-confidence FP & FN
    err_records = []
    for idx, (text, yt, yp, prob) in enumerate(zip(test_texts, y_true, y_pred, pos_probs)):
        if yt != yp:
            conf = prob if yp == 1 else (1.0 - prob)
            err_type = "False Positive (부정->긍정 오분류)" if yp == 1 else "False Negative (긍정->부정 오분류)"
            err_records.append(
                {
                    "test_idx": idx,
                    "error_type": err_type,
                    "true_label": yt,
                    "pred_label": yp,
                    "pred_confidence": round(float(conf), 4),
                    "pos_prob": round(float(prob), 4),
                    "text": text,
                }
            )
    err_df = pd.DataFrame(err_records)
    fp_top = err_df[err_df["pred_label"] == 1].sort_values("pred_confidence", ascending=False).head(8)
    fn_top = err_df[err_df["pred_label"] == 0].sort_values("pred_confidence", ascending=False).head(8)
    pd.concat([fp_top, fn_top], ignore_index=True).to_csv(results_dir / "error_cases.csv", index=False)

    print(f"\nBest model by Val Macro F1: {best_name}")
    print(all_df.to_string(index=False))


if __name__ == "__main__":
    main()
