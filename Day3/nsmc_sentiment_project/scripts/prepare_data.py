"""Download NSMC raw TSV files, clean data, plot EDA, and export stratified splits."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.tokenizer import get_tokenizer

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def download_if_missing(url: str, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 0:
        return
    print(f"Downloading {url} -> {target_path}")
    urllib.request.urlretrieve(url, target_path)


def clean_frame(df: pd.DataFrame, *, deduplicate: bool) -> tuple[pd.DataFrame, dict[str, int]]:
    raw_rows = len(df)
    work = df.copy()
    work["document"] = work["document"].fillna("").astype(str).str.strip()
    non_empty_mask = work["document"].str.len() > 0
    missing_dropped = int((~non_empty_mask).sum())
    work = work.loc[non_empty_mask, ["document", "label"]].copy()

    dup_dropped = 0
    if deduplicate:
        before_dup = len(work)
        work = work.drop_duplicates(subset=["document"], keep="first")
        dup_dropped = before_dup - len(work)

    work = work.rename(columns={"document": "text"}).reset_index(drop=True)
    work["label"] = work["label"].astype(int)
    return work, {
        "raw_rows": raw_rows,
        "missing_dropped": missing_dropped,
        "dup_dropped": dup_dropped,
        "clean_rows": len(work),
    }


def plot_eda(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_path: Path,
) -> dict[str, float]:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sample_texts = train_df["text"].iloc[:10000].tolist()
    ws_tok = get_tokenizer("whitespace")
    kiwi_tok = get_tokenizer("kiwi_morph")
    ws_lens = [len(tokens) for tokens in ws_tok.tokenize_batch(sample_texts)]
    kiwi_lens = [len(tokens) for tokens in kiwi_tok.tokenize_batch(sample_texts)]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Class distribution across splits
    split_names = ["Train", "Valid", "Test"]
    split_frames = [train_df, valid_df, test_df]
    neg_counts = [int((f["label"] == 0).sum()) for f in split_frames]
    pos_counts = [int((f["label"] == 1).sum()) for f in split_frames]
    x = range(len(split_names))
    axes[0].bar([i - 0.18 for i in x], neg_counts, width=0.35, label="부정 (0)", color="#E07A5F")
    axes[0].bar([i + 0.18 for i in x], pos_counts, width=0.35, label="긍정 (1)", color="#3D405B")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(split_names)
    axes[0].set_title("데이터 분할별 감성 라벨 분포")
    axes[0].set_ylabel("리뷰 수")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    # 2. Character length distribution by sentiment
    char_lens_neg = train_df.loc[train_df["label"] == 0, "text"].str.len().clip(upper=140)
    char_lens_pos = train_df.loc[train_df["label"] == 1, "text"].str.len().clip(upper=140)
    axes[1].hist(char_lens_neg, bins=35, alpha=0.55, label="부정 (0)", color="#E07A5F", density=True)
    axes[1].hist(char_lens_pos, bins=35, alpha=0.55, label="긍정 (1)", color="#3D405B", density=True)
    axes[1].set_title("리뷰 문자 길이 분포 (Train)")
    axes[1].set_xlabel("문자 수 (자)")
    axes[1].set_ylabel("밀도")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    # 3. Token count comparison (Whitespace vs Kiwi)
    axes[2].hist(ws_lens, bins=30, range=(0, 60), alpha=0.55, label="공백 split()", color="#81B29A", density=True)
    axes[2].hist(kiwi_lens, bins=30, range=(0, 60), alpha=0.55, label="Kiwi 형태소", color="#F2CC8F", density=True)
    axes[2].set_title("토크나이저별 토큰 수 분포 (1만 건 표본)")
    axes[2].set_xlabel("문장당 토큰 수")
    axes[2].set_ylabel("밀도")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return {
        "train_avg_chars": float(train_df["text"].str.len().mean()),
        "train_p95_chars": float(train_df["text"].str.len().quantile(0.95)),
        "sample_avg_ws_tokens": float(sum(ws_lens) / len(ws_lens)),
        "sample_avg_kiwi_tokens": float(sum(kiwi_lens) / len(kiwi_lens)),
    }


def main() -> None:
    cfg = yaml.safe_load((PROJECT_DIR / "configs" / "default.yaml").read_text(encoding="utf-8"))
    raw_dir = PROJECT_DIR / "data" / "raw"
    proc_dir = PROJECT_DIR / "data" / "processed"
    results_dir = PROJECT_DIR / "outputs" / "results"
    figures_dir = PROJECT_DIR / "outputs" / "figures"

    proc_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train_raw_path = raw_dir / "ratings_train.txt"
    test_raw_path = raw_dir / "ratings_test.txt"
    download_if_missing(cfg["urls"]["train"], train_raw_path)
    download_if_missing(cfg["urls"]["test"], test_raw_path)

    raw_train_df = pd.read_csv(train_raw_path, sep="\t")
    raw_test_df = pd.read_csv(test_raw_path, sep="\t")

    cleaned_train_full, train_stats = clean_frame(raw_train_df, deduplicate=True)
    # Keep non-empty test reviews intact (track duplicate/overlap diagnostics separately)
    test_df, test_stats = clean_frame(raw_test_df, deduplicate=False)

    train_texts_set = set(cleaned_train_full["text"])
    train_test_exact_overlap = int(test_df["text"].isin(train_texts_set).sum())

    train_df, valid_df = train_test_split(
        cleaned_train_full,
        test_size=float(cfg["data"]["valid_ratio"]),
        random_state=int(cfg["seed"]),
        stratify=cleaned_train_full["label"],
    )
    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True)

    train_df.to_csv(proc_dir / "train.csv", index=False)
    valid_df.to_csv(proc_dir / "valid.csv", index=False)
    test_df.to_csv(proc_dir / "test.csv", index=False)

    eda_metrics = plot_eda(train_df, valid_df, test_df, figures_dir / "eda_distribution.png")

    summary_rows = [
        {"metric": "raw_train_rows", "value": train_stats["raw_rows"]},
        {"metric": "train_missing_dropped", "value": train_stats["missing_dropped"]},
        {"metric": "train_duplicates_dropped", "value": train_stats["dup_dropped"]},
        {"metric": "clean_train_total", "value": train_stats["clean_rows"]},
        {"metric": "train_split_rows", "value": len(train_df)},
        {"metric": "valid_split_rows", "value": len(valid_df)},
        {"metric": "raw_test_rows", "value": test_stats["raw_rows"]},
        {"metric": "test_missing_dropped", "value": test_stats["missing_dropped"]},
        {"metric": "test_split_rows", "value": len(test_df)},
        {"metric": "train_pos_ratio", "value": round(float(train_df["label"].mean()), 4)},
        {"metric": "valid_pos_ratio", "value": round(float(valid_df["label"].mean()), 4)},
        {"metric": "test_pos_ratio", "value": round(float(test_df["label"].mean()), 4)},
        {"metric": "train_test_exact_overlap_rows", "value": train_test_exact_overlap},
        {"metric": "train_avg_char_length", "value": round(eda_metrics["train_avg_chars"], 2)},
        {"metric": "train_p95_char_length", "value": round(eda_metrics["train_p95_chars"], 2)},
        {"metric": "sample_avg_ws_tokens", "value": round(eda_metrics["sample_avg_ws_tokens"], 2)},
        {"metric": "sample_avg_kiwi_tokens", "value": round(eda_metrics["sample_avg_kiwi_tokens"], 2)},
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "eda_summary.csv", index=False)

    print("NSMC data preparation completed:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
