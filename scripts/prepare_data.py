"""Prepare a balanced multilingual reference dataset from MACD train splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Map canonical language names to the MACD dataset_80_10_10 train filenames.
# Note: the Malayalam file in dataset_80_10_10 is spelled "malyalam_train.csv".
LANGUAGE_TRAIN_FILES: dict[str, str] = {
    "hindi": "hindi_train.csv",
    "tamil": "tamil_train.csv",
    "telugu": "telugu_train.csv",
    "malayalam": "malyalam_train.csv",
    "kannada": "kannada_train.csv",
}

VALID_LABELS: tuple[int, int] = (0, 1)  # 0 = abusive, 1 = non-abusive
DEFAULT_INPUT_DIR = Path("dataset_80_10_10")
DEFAULT_OUTPUT_PATH = Path("data/reference_comments.csv")
DEFAULT_SAMPLES_PER_LABEL = 9266  # Max balanced count across all 5 languages (Malayalam abusive cap)
DEFAULT_SEED = 42


def load_and_clean_language(csv_path: Path, language: str) -> pd.DataFrame:
    """Load one language train CSV and drop invalid, empty, or conflicting rows."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing dataset file: {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8")
    required = {"label", "text"}
    if not required.issubset(df.columns):
        missing = sorted(required - set(df.columns))
        raise ValueError(f"{csv_path} is missing required columns: {missing}")

    cleaned = df[["label", "text"]].copy()
    cleaned["label"] = pd.to_numeric(cleaned["label"], errors="coerce")
    cleaned = cleaned.dropna(subset=["label", "text"])
    cleaned["label"] = cleaned["label"].astype(int)
    cleaned = cleaned[cleaned["label"].isin(VALID_LABELS)]

    cleaned["text"] = cleaned["text"].astype(str).str.strip()
    cleaned = cleaned[cleaned["text"] != ""]

    # Deduplicate exact (text, label) pairs and exclude texts with conflicting labels.
    cleaned = cleaned.drop_duplicates(subset=["text", "label"])
    label_counts = cleaned.groupby("text")["label"].nunique()
    unambiguous_texts = label_counts[label_counts == 1].index
    cleaned = cleaned[cleaned["text"].isin(unambiguous_texts)].copy()

    cleaned["language"] = language
    return cleaned.reset_index(drop=True)


def sample_language_split(
    df: pd.DataFrame, samples_per_label: int, seed: int
) -> pd.DataFrame:
    """Sample an equal number of rows per label from a single language DataFrame."""
    sampled_parts: list[pd.DataFrame] = []
    for label in VALID_LABELS:
        subset = df[df["label"] == label]
        if len(subset) < samples_per_label:
            lang = df["language"].iloc[0] if not df.empty else "unknown"
            raise ValueError(
                f"Not enough rows for {lang} label={label}: "
                f"found {len(subset)}, need {samples_per_label}"
            )
        sampled = subset.sample(n=samples_per_label, random_state=seed + label)
        sampled_parts.append(sampled)

    return pd.concat(sampled_parts, ignore_index=True)


def prepare_reference_dataset(
    input_dir: Path,
    output_path: Path,
    samples_per_label: int = DEFAULT_SAMPLES_PER_LABEL,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Build and write the balanced reference comments CSV across all languages."""
    if samples_per_label <= 0:
        raise ValueError("samples_per_label must be positive")

    language_frames: list[pd.DataFrame] = []
    for idx, (language, filename) in enumerate(LANGUAGE_TRAIN_FILES.items()):
        cleaned = load_and_clean_language(input_dir / filename, language)
        sampled = sample_language_split(
            cleaned,
            samples_per_label=samples_per_label,
            seed=seed + idx * 10,
        )
        language_frames.append(sampled)

    combined = pd.concat(language_frames, ignore_index=True)
    combined.insert(0, "id", range(len(combined)))
    combined = combined[["id", "language", "label", "text"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False, encoding="utf-8")
    return combined


def parse_args() -> argparse.Namespace:
    """Parse command-line options for data preparation."""
    parser = argparse.ArgumentParser(
        description="Sample a balanced multilingual reference dataset from MACD train splits."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Directory containing MACD CSV splits (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--samples-per-label",
        type=int,
        default=DEFAULT_SAMPLES_PER_LABEL,
        help=f"Rows to sample per label per language (default: {DEFAULT_SAMPLES_PER_LABEL})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Fixed random seed for deterministic sampling (default: {DEFAULT_SEED})",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    result = prepare_reference_dataset(
        input_dir=args.input_dir,
        output_path=args.output,
        samples_per_label=args.samples_per_label,
        seed=args.seed,
    )

    counts = (
        result.groupby(["language", "label"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={0: "abusive (0)", 1: "non-abusive (1)"})
    )
    print(f"Wrote {len(result)} reference comments to {args.output}")
    print(counts.to_string())


if __name__ == "__main__":
    main()
