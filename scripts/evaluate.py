"""Evaluate BhashaShield nearest-neighbor scoring on MACD val or test splits."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.embed import embed  # noqa: E402
from app.search import (  # noqa: E402
    RESULT_LIKELY_HURTFUL,
    RESULT_NO_MATCH,
    RESULT_UNCLEAR,
    SearchIndex,
)

LANGUAGE_SPLIT_PREFIXES: dict[str, str] = {
    "hindi": "hindi",
    "tamil": "tamil",
    "telugu": "telugu",
    "malayalam": "malyalam",  # Matches dataset_80_10_10 filename spelling
    "kannada": "kannada",
}

DEFAULT_INPUT_DIR = PROJECT_ROOT / "dataset_80_10_10"
DEFAULT_BATCH_SIZE = 512


def load_eval_split(
    input_dir: Path, split: str, max_per_language: int | None
) -> pd.DataFrame:
    """Load cleaned evaluation rows across all five languages."""
    frames: list[pd.DataFrame] = []
    for language, prefix in LANGUAGE_SPLIT_PREFIXES.items():
        csv_path = input_dir / f"{prefix}_{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing evaluation file: {csv_path}")

        df = pd.read_csv(csv_path, encoding="utf-8")[["label", "text"]].copy()
        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        df = df.dropna(subset=["label", "text"])
        df["label"] = df["label"].astype(int)
        df = df[df["label"].isin((0, 1))]
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"] != ""]
        df["language"] = language

        if max_per_language is not None and max_per_language > 0 and len(df) > max_per_language:
            df = df.sample(n=max_per_language, random_state=42)

        frames.append(df.reset_index(drop=True))

    return pd.concat(frames, ignore_index=True)


def compute_binary_metrics(y_true_abusive: np.ndarray, y_pred_abusive: np.ndarray) -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 for abusive detection."""
    tp = int(np.sum((y_true_abusive == 1) & (y_pred_abusive == 1)))
    fp = int(np.sum((y_true_abusive == 0) & (y_pred_abusive == 1)))
    fn = int(np.sum((y_true_abusive == 1) & (y_pred_abusive == 0)))
    tn = int(np.sum((y_true_abusive == 0) & (y_pred_abusive == 0)))

    total = len(y_true_abusive)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_split(
    input_dir: Path,
    split: str,
    max_per_language: int | None,
    batch_size: int,
) -> pd.DataFrame:
    """Embed and score evaluation comments against the active SearchIndex."""
    index = SearchIndex()
    eval_df = load_eval_split(input_dir, split=split, max_per_language=max_per_language)
    texts = eval_df["text"].tolist()

    query_batches: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        query_batches.append(embed(texts[start : start + batch_size]))
    query_vectors = np.vstack(query_batches).astype(np.float32, copy=False)

    results: list[str] = []
    scores: list[float] = []
    max_sims: list[float] = []
    for row_idx in range(len(query_vectors)):
        scored = index.score_vector(query_vectors[row_idx])
        results.append(scored["result"])
        scores.append(scored["score"])
        max_sims.append(scored["max_similarity"])

    eval_df["pred_result"] = results
    eval_df["score"] = scores
    eval_df["max_similarity"] = max_sims
    return eval_df


def print_report(eval_df: pd.DataFrame, split: str, embed_mode: str) -> None:
    """Print per-language and overall evaluation summary without printing raw texts."""
    print(f"Evaluation split={split} | EMBED_MODE={embed_mode} | rows={len(eval_df)}")
    print("-" * 72)

    rows = []
    for language, group in eval_df.groupby("language"):
        y_true = (group["label"].to_numpy() == 0).astype(int)
        y_pred = (group["pred_result"].to_numpy() == RESULT_LIKELY_HURTFUL).astype(int)
        metrics = compute_binary_metrics(y_true, y_pred)
        counts = group["pred_result"].value_counts()
        rows.append(
            {
                "language": language,
                "n": len(group),
                "likely_hurtful": int(counts.get(RESULT_LIKELY_HURTFUL, 0)),
                "unclear": int(counts.get(RESULT_UNCLEAR, 0)),
                "no_match": int(counts.get(RESULT_NO_MATCH, 0)),
                "acc": round(metrics["accuracy"], 4),
                "prec": round(metrics["precision"], 4),
                "rec": round(metrics["recall"], 4),
                "f1": round(metrics["f1"], 4),
                "mean_max_sim": round(float(group["max_similarity"].mean()), 4),
            }
        )

    y_true_all = (eval_df["label"].to_numpy() == 0).astype(int)
    y_pred_all = (eval_df["pred_result"].to_numpy() == RESULT_LIKELY_HURTFUL).astype(int)
    overall = compute_binary_metrics(y_true_all, y_pred_all)
    counts_all = eval_df["pred_result"].value_counts()
    rows.append(
        {
            "language": "OVERALL",
            "n": len(eval_df),
            "likely_hurtful": int(counts_all.get(RESULT_LIKELY_HURTFUL, 0)),
            "unclear": int(counts_all.get(RESULT_UNCLEAR, 0)),
            "no_match": int(counts_all.get(RESULT_NO_MATCH, 0)),
            "acc": round(overall["accuracy"], 4),
            "prec": round(overall["precision"], 4),
            "rec": round(overall["recall"], 4),
            "f1": round(overall["f1"], 4),
            "mean_max_sim": round(float(eval_df["max_similarity"].mean()), 4),
        }
    )

    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate BhashaShield scoring on MACD val/test splits."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing MACD CSV splits (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Dataset split to evaluate (default: val)",
    )
    parser.add_argument(
        "--max-per-language",
        type=int,
        default=500,
        help="Max rows per language to evaluate (0 for full split, default: 500)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Embedding batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    max_rows = args.max_per_language if args.max_per_language > 0 else None
    index = SearchIndex()
    eval_df = evaluate_split(
        input_dir=args.input_dir,
        split=args.split,
        max_per_language=max_rows,
        batch_size=args.batch_size,
    )
    print_report(eval_df, split=args.split, embed_mode=index.embed_mode)


if __name__ == "__main__":
    main()
