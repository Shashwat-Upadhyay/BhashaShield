"""Tune KNN (k, distance power p, and low/high cutoffs) on MACD validation data."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from app.embed import embed  # noqa: E402
from app.search import get_active_vectors_path, load_config  # noqa: E402

DATASET_DIR = PROJECT_ROOT / "dataset_80_10_10"
REF_CSV = PROJECT_ROOT / "data" / "reference_comments.csv"
EVAL_OUT_MD = PROJECT_ROOT / "evaluation" / "knn_tuning.md"

LANGUAGE_VAL_FILES: dict[str, str] = {
    "hindi": "hindi_val.csv",
    "tamil": "tamil_val.csv",
    "telugu": "telugu_val.csv",
    "malayalam": "malyalam_val.csv",
    "kannada": "kannada_val.csv",
}

K_VALUES: tuple[int, ...] = (5, 15, 31, 51)
P_VALUES: tuple[int, ...] = (1, 2, 4, 8)
DEFAULT_VAL_PER_LABEL = 1000
DEFAULT_SEED = 42
MAX_FAR = 0.10
MAX_MAR = 0.10


def load_clean_validation(ref_texts: set[str], per_label: int, seed: int) -> pd.DataFrame:
    """Load validation splits, remove reference overlaps, and sample evenly."""
    sampled_parts: list[pd.DataFrame] = []
    removed_overlap_total = 0

    for idx, (language, filename) in enumerate(LANGUAGE_VAL_FILES.items()):
        csv_path = DATASET_DIR / filename
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing validation file: {csv_path}")

        df = pd.read_csv(csv_path, encoding="utf-8")[["label", "text"]].copy()
        df["label"] = pd.to_numeric(df["label"], errors="coerce")
        df = df.dropna(subset=["label", "text"])
        df["label"] = df["label"].astype(int)
        df = df[df["label"].isin((0, 1))]
        df["text"] = df["text"].astype(str).str.strip()
        df = df[df["text"] != ""]

        before = len(df)
        df = df[~df["text"].isin(ref_texts)].copy()
        removed_overlap_total += before - len(df)
        df["language"] = language

        for label in (0, 1):
            subset = df[df["label"] == label]
            if len(subset) < per_label:
                raise ValueError(
                    f"Not enough validation rows for {language} label={label}: "
                    f"found {len(subset)}, need {per_label}"
                )
            sampled_parts.append(
                subset.sample(n=per_label, random_state=seed + idx * 10 + label)
            )

    val_df = pd.concat(sampled_parts, ignore_index=True)
    val_df.attrs["removed_overlap_total"] = removed_overlap_total
    return val_df[["language", "label", "text"]]


def load_or_embed_validation(
    ref_texts: set[str],
    embed_mode: str,
    per_label: int,
    seed: int,
    dim: int,
    chunk_size: int = 512,
) -> tuple[pd.DataFrame, np.ndarray, int]:
    """Load cached validation sample & embeddings, calling embed() only for missing rows."""
    cache_csv = PROJECT_ROOT / "data" / f"val_tune_sample_{per_label}_s{seed}.csv"
    cache_npy = PROJECT_ROOT / "data" / f"val_tune_vectors_{embed_mode}_{per_label}_s{seed}.npy"
    cache_meta = PROJECT_ROOT / "data" / f"val_tune_meta_{embed_mode}_{per_label}_s{seed}.json"
    part_npy = PROJECT_ROOT / "data" / f"val_tune_vectors_{embed_mode}_{per_label}_s{seed}.part.npy"
    part_prog = PROJECT_ROOT / "data" / f"val_tune_vectors_{embed_mode}_{per_label}_s{seed}.progress.json"

    if cache_csv.exists() and cache_npy.exists() and cache_meta.exists():
        val_df = pd.read_csv(cache_csv, encoding="utf-8")
        val_vecs = np.load(cache_npy).astype(np.float32, copy=False)
        with cache_meta.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if len(val_df) == val_vecs.shape[0] and meta.get("embed_mode") == embed_mode:
            print(
                f"Loaded cached validation vectors: {cache_npy} "
                f"(shape={val_vecs.shape}, overlap_removed={meta.get('removed_overlap_total', 0)})"
            )
            return val_df, val_vecs, int(meta.get("removed_overlap_total", 0))

    val_df = load_clean_validation(ref_texts=ref_texts, per_label=per_label, seed=seed)
    removed_overlap = int(val_df.attrs.get("removed_overlap_total", 0))
    val_df.to_csv(cache_csv, index=False, encoding="utf-8")

    texts = val_df["text"].tolist()
    n_total = len(texts)
    if part_npy.exists() and part_prog.exists():
        mm = np.lib.format.open_memmap(part_npy, mode="r+")
        with part_prog.open("r", encoding="utf-8") as f:
            start_pos = int(json.load(f).get("completed", 0))
        assert mm.shape == (n_total, dim)
        print(f"Resuming validation embedding from {start_pos}/{n_total}...", flush=True)
    else:
        mm = np.lib.format.open_memmap(part_npy, mode="w+", dtype=np.float32, shape=(n_total, dim))
        start_pos = 0

    for start in range(start_pos, n_total, chunk_size):
        batch = texts[start : start + chunk_size]
        mm[start : start + len(batch)] = embed(batch)
        mm.flush()
        done = start + len(batch)
        with part_prog.open("w", encoding="utf-8") as f:
            json.dump({"completed": done, "total": n_total}, f)
        print(f"Embedded validation rows: {done}/{n_total}", flush=True)

    val_vecs = np.asarray(mm, dtype=np.float32).copy()
    del mm
    np.save(cache_npy, val_vecs)
    part_npy.unlink(missing_ok=True)
    part_prog.unlink(missing_ok=True)

    with cache_meta.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "embed_mode": embed_mode,
                "per_label": per_label,
                "seed": seed,
                "rows": len(val_df),
                "removed_overlap_total": removed_overlap,
            },
            f,
            indent=2,
        )
    return val_df, val_vecs, removed_overlap


def compute_top_neighbors(
    val_vecs: np.ndarray,
    ref_vecs: np.ndarray,
    ref_labels: np.ndarray,
    max_k: int,
    chunk_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sorted top max_k neighbor similarities and labels once."""
    n_val = len(val_vecs)
    top_sims = np.empty((n_val, max_k), dtype=np.float32)
    top_labels = np.empty((n_val, max_k), dtype=np.int64)

    for start in range(0, n_val, chunk_size):
        q_chunk = val_vecs[start : start + chunk_size]
        sims = q_chunk @ ref_vecs.T
        idx = np.argpartition(sims, -max_k, axis=1)[:, -max_k:]
        row_idx = np.arange(len(q_chunk))[:, None]
        chunk_sims = sims[row_idx, idx]
        order = np.argsort(chunk_sims, axis=1)[:, ::-1]
        sorted_sims = np.take_along_axis(chunk_sims, order, axis=1)
        sorted_idx = np.take_along_axis(idx, order, axis=1)

        top_sims[start : start + len(q_chunk)] = sorted_sims
        top_labels[start : start + len(q_chunk)] = ref_labels[sorted_idx]

    return top_sims, top_labels


def score_k_p(
    top_sims: np.ndarray, top_labels: np.ndarray, k: int, p: int
) -> np.ndarray:
    """Compute abusive similarity-weighted share using top k neighbors and power p."""
    sims_k = top_sims[:, :k]
    labels_k = top_labels[:, :k]
    weights = np.clip(sims_k, 0.0, None) ** p
    total_w = weights.sum(axis=1)
    abusive_w = np.where(labels_k == 0, weights, 0.0).sum(axis=1)
    safe_total = np.where(total_w > 0.0, total_w, 1.0)
    return np.where(total_w > 0.0, abusive_w / safe_total, 0.0).astype(np.float64)


def optimize_cutoffs(
    scores: np.ndarray,
    labels: np.ndarray,
    max_far: float = MAX_FAR,
    max_mar: float = MAX_MAR,
) -> tuple[float, float, bool]:
    """Choose 4-decimal (low, high) meeting FAR <= max_far, MAR <= max_mar with min Unclear."""
    abusive_scores = np.sort(scores[labels == 0])
    non_abusive_scores = np.sort(scores[labels == 1])

    candidates = np.round(np.linspace(0.0, 1.0, 10001), 4)

    # Smallest high in [0, 1] achieving false alarm rate <= max_far
    ge_counts = len(non_abusive_scores) - np.searchsorted(
        non_abusive_scores, candidates, side="left"
    )
    far_vals = ge_counts / len(non_abusive_scores)
    feasible_high = candidates[far_vals <= max_far]
    high_ok = len(feasible_high) > 0
    if high_ok:
        high = float(feasible_high[0])
    else:
        min_far = float(far_vals.min())
        high = float(candidates[far_vals == min_far][0])

    # Largest low in [0, 1] achieving missed abuse rate <= max_mar
    lt_counts = np.searchsorted(abusive_scores, candidates, side="left")
    mar_vals = lt_counts / len(abusive_scores)
    feasible_low = candidates[mar_vals <= max_mar]
    low_ok = len(feasible_low) > 0
    if low_ok:
        low = float(feasible_low[-1])
    else:
        min_mar = float(mar_vals.min())
        low = float(candidates[mar_vals == min_mar][-1])

    # If the model separates well enough that low > high, collapse the Unclear band.
    if low > high:
        mid = round((low + high) / 2.0, 4)
        low = mid
        high = mid

    return low, high, bool(high_ok and low_ok)


def evaluate_cutoffs(
    scores: np.ndarray, labels: np.ndarray, low: float, high: float
) -> dict[str, float]:
    """Compute abusive precision/recall, false alarm rate, missed abuse rate, and Unclear rate."""
    is_abusive = labels == 0
    is_non_abusive = labels == 1

    pred_hurtful = scores >= high
    pred_nomatch = scores < low
    pred_unclear = (~pred_hurtful) & (~pred_nomatch)

    tp = int(np.sum(is_abusive & pred_hurtful))
    fp = int(np.sum(is_non_abusive & pred_hurtful))
    n_abusive = int(np.sum(is_abusive))
    n_non_abusive = int(np.sum(is_non_abusive))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / n_abusive if n_abusive else 0.0
    far = fp / n_non_abusive if n_non_abusive else 0.0
    mar = int(np.sum(is_abusive & pred_nomatch)) / n_abusive if n_abusive else 0.0
    unclear_rate = float(np.mean(pred_unclear))

    return {
        "precision": precision,
        "recall": recall,
        "far": far,
        "mar": mar,
        "unclear_rate": unclear_rate,
    }


def format_pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def build_markdown_report(
    embed_mode: str,
    ref_count: int,
    val_df: pd.DataFrame,
    removed_overlap: int,
    app_low: float,
    app_high: float,
    baseline_app_metrics: dict[str, float],
    baseline_app_lang: list[dict[str, Any]],
    results: list[dict[str, Any]],
    per_lang_results: dict[tuple[int, int], list[dict[str, Any]]],
    best_three: list[dict[str, Any]],
) -> str:
    """Format the full tuning experiment results as Markdown."""
    lines: list[str] = [
        "# KNN Neighbor Vote Tuning (`scripts/tune_knn.py`)",
        "",
        "## Experiment Setup",
        f"- **Embedding mode:** `{embed_mode}` (Param 2 Embedding only; no trained classifier, LLM, or re-ranker)",
        f"- **Reference set:** `data/reference_comments.csv` (`{ref_count:,}` rows, balanced across 5 languages)",
        f"- **Validation sample:** `{len(val_df):,}` rows (`{len(val_df) // 10:,}` per label per language, fixed seed `{DEFAULT_SEED}`)",
        f"- **Reference-overlap rows excluded before sampling:** `{removed_overlap}`",
        "- **Weighting:** `clip(similarity, 0) ** p` for `k in {5, 15, 31, 51}` and `p in {1, 2, 4, 8}`",
        "- **Cutoff targets:** False alarm rate `<= 10.00%` (non-abusive marked `Likely hurtful`), Missed abuse rate `<= 10.00%` (abusive marked `No match`), minimizing `Unclear rate`.",
        "",
        "### Metric Definitions",
        "- **Precision (abusive):** `TP / (TP + FP)` among rows predicted `Likely hurtful` (`score >= high`).",
        "- **Recall (abusive):** `TP / all_abusive` (fraction of abusive rows predicted `Likely hurtful`).",
        "- **False alarm rate (FAR):** fraction of non-abusive rows predicted `Likely hurtful` (`score >= high`).",
        "- **Missed abuse rate (MAR):** fraction of abusive rows predicted `No match` (`score < low`).",
        "- **Unclear rate:** fraction of all rows with `low <= score < high`.",
        "",
        f"## Current App Baseline (`k=15, p=1`, `low={app_low:.2f}, high={app_high:.2f}` from `config.json`)",
        "",
        "| Scope | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Overall** | {format_pct(baseline_app_metrics['precision'])} | {format_pct(baseline_app_metrics['recall'])} | {format_pct(baseline_app_metrics['far'])} | {format_pct(baseline_app_metrics['mar'])} | {format_pct(baseline_app_metrics['unclear_rate'])} |",
    ]
    for row in baseline_app_lang:
        lines.append(
            f"| {row['language'].title()} | {format_pct(row['precision'])} | {format_pct(row['recall'])} | "
            f"{format_pct(row['far'])} | {format_pct(row['mar'])} | {format_pct(row['unclear_rate'])} |"
        )

    lines.extend(
        [
            "",
            "## All 16 `(k, p)` Settings With Target-Calibrated Cut-Offs (`FAR <= 10%`, `MAR <= 10%`)",
            "",
            "| k | p | Low | High | Targets Met | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate | Note |",
            "| ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )

    for r in results:
        note = "Baseline (k=15, p=1)" if (r["k"] == 15 and r["p"] == 1) else ""
        met = "Yes" if r["targets_met"] else "No"
        lines.append(
            f"| {r['k']} | {r['p']} | {r['low']:.4f} | {r['high']:.4f} | {met} | "
            f"{format_pct(r['precision'])} | {format_pct(r['recall'])} | {format_pct(r['far'])} | "
            f"{format_pct(r['mar'])} | {format_pct(r['unclear_rate'])} | {note} |"
        )

    lines.extend(
        [
            "",
            "## Best Three Settings (Lowest Unclear Rate Meeting Targets)",
            "",
            "| Rank | k | p | Low | High | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for rank, r in enumerate(best_three, start=1):
        lines.append(
            f"| #{rank} | {r['k']} | {r['p']} | {r['low']:.4f} | {r['high']:.4f} | "
            f"{format_pct(r['precision'])} | {format_pct(r['recall'])} | {format_pct(r['far'])} | "
            f"{format_pct(r['mar'])} | {format_pct(r['unclear_rate'])} |"
        )

    lines.extend(["", "## Per-Language Results Across All 16 Settings", ""])
    for r in results:
        key = (r["k"], r["p"])
        tag = " — Baseline" if key == (15, 1) else ""
        lines.extend(
            [
                f"### `k={r['k']}, p={r['p']}` (`low={r['low']:.4f}`, `high={r['high']:.4f}`{tag})",
                "",
                "| Language | Precision | Recall | False Alarm Rate | Missed Abuse Rate | Unclear Rate |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in per_lang_results[key]:
            lines.append(
                f"| {row['language'].title()} | {format_pct(row['precision'])} | {format_pct(row['recall'])} | "
                f"{format_pct(row['far'])} | {format_pct(row['mar'])} | {format_pct(row['unclear_rate'])} |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune k, p, and cutoffs on MACD validation data.")
    parser.add_argument("--val-per-label", type=int, default=DEFAULT_VAL_PER_LABEL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=EVAL_OUT_MD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()
    embed_mode, ref_vecs_path = get_active_vectors_path()

    if not REF_CSV.exists():
        raise FileNotFoundError(f"Missing reference CSV: {REF_CSV}")
    if not ref_vecs_path.exists():
        raise FileNotFoundError(f"Missing reference vectors: {ref_vecs_path}")

    ref_df = pd.read_csv(REF_CSV, encoding="utf-8")
    ref_labels = ref_df["label"].to_numpy(dtype=np.int64)
    ref_texts = set(ref_df["text"].astype(str).str.strip())
    ref_vecs = np.load(ref_vecs_path).astype(np.float32, copy=False)
    assert ref_vecs.shape[0] == len(ref_labels)

    val_df, val_vecs, removed_overlap = load_or_embed_validation(
        ref_texts=ref_texts,
        embed_mode=embed_mode,
        per_label=args.val_per_label,
        seed=args.seed,
        dim=int(ref_vecs.shape[1]),
    )
    val_labels = val_df["label"].to_numpy(dtype=np.int64)
    val_langs = val_df["language"].to_numpy()

    print(f"Computing top-{max(K_VALUES)} neighbors across {len(ref_labels)} reference vectors...")
    top_sims, top_labels = compute_top_neighbors(
        val_vecs=val_vecs,
        ref_vecs=ref_vecs,
        ref_labels=ref_labels,
        max_k=max(K_VALUES),
    )

    app_low = float(cfg["unclear_threshold"])
    app_high = float(cfg["likely_hurtful_threshold"])

    baseline_scores = score_k_p(top_sims, top_labels, k=15, p=1)
    baseline_app_metrics = evaluate_cutoffs(baseline_scores, val_labels, app_low, app_high)
    baseline_app_lang: list[dict[str, Any]] = []
    for lang in LANGUAGE_VAL_FILES:
        m = val_langs == lang
        lm = evaluate_cutoffs(baseline_scores[m], val_labels[m], app_low, app_high)
        baseline_app_lang.append({"language": lang, **lm})

    results: list[dict[str, Any]] = []
    per_lang_results: dict[tuple[int, int], list[dict[str, Any]]] = {}

    for k in K_VALUES:
        for p in P_VALUES:
            scores = score_k_p(top_sims, top_labels, k=k, p=p)
            low, high, targets_met = optimize_cutoffs(scores, val_labels)
            overall = evaluate_cutoffs(scores, val_labels, low, high)
            results.append(
                {
                    "k": k,
                    "p": p,
                    "low": low,
                    "high": high,
                    "targets_met": targets_met,
                    **overall,
                }
            )
            lang_rows = []
            for lang in LANGUAGE_VAL_FILES:
                m = val_langs == lang
                lm = evaluate_cutoffs(scores[m], val_labels[m], low, high)
                lang_rows.append({"language": lang, **lm})
            per_lang_results[(k, p)] = lang_rows

    feasible = [r for r in results if r["targets_met"]]
    ranked_pool = feasible if feasible else results
    best_three = sorted(
        ranked_pool,
        key=lambda r: (
            r["unclear_rate"],
            max(0.0, r["far"] - MAX_FAR) + max(0.0, r["mar"] - MAX_MAR),
            -r["recall"],
        ),
    )[:3]

    md_text = build_markdown_report(
        embed_mode=embed_mode,
        ref_count=len(ref_labels),
        val_df=val_df,
        removed_overlap=removed_overlap,
        app_low=app_low,
        app_high=app_high,
        baseline_app_metrics=baseline_app_metrics,
        baseline_app_lang=baseline_app_lang,
        results=results,
        per_lang_results=per_lang_results,
        best_three=best_three,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md_text, encoding="utf-8")
    print(f"Saved tuning report to {args.output}")
    print("\nBest three settings:")
    for rank, r in enumerate(best_three, start=1):
        print(
            f"#{rank}: k={r['k']}, p={r['p']}, low={r['low']:.4f}, high={r['high']:.4f}, "
            f"met={r['targets_met']} | prec={r['precision']:.4f}, rec={r['recall']:.4f}, "
            f"far={r['far']:.4f}, mar={r['mar']:.4f}, unclear={r['unclear_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
