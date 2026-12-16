"""Build normalized reference embedding vectors for the active EMBED_MODE."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.embed import embed  # noqa: E402

load_dotenv()

DEFAULT_INPUT_CSV = PROJECT_ROOT / "data" / "reference_comments.csv"
VECTOR_OUTPUT_BY_MODE: dict[str, Path] = {
    "mock": PROJECT_ROOT / "data" / "vectors_mock.npy",
    "api": PROJECT_ROOT / "data" / "vectors_api.npy",
}
DEFAULT_BATCH_SIZE = 512


def get_active_mode() -> str:
    """Read and validate EMBED_MODE from the environment."""
    mode = os.getenv("EMBED_MODE", "mock").strip().lower()
    if mode not in VECTOR_OUTPUT_BY_MODE:
        raise ValueError(f"Unsupported EMBED_MODE: {mode!r}. Expected 'mock' or 'api'.")
    return mode


def _texts_fingerprint(texts: list[str]) -> str:
    """Compute a stable hash of the input texts to validate checkpoints."""
    hasher = hashlib.sha256()
    for text in texts:
        hasher.update(text.encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()


def _load_checkpoint(
    checkpoint_path: Path, expected_fingerprint: str, expected_total: int
) -> tuple[list[np.ndarray], int]:
    """Load compatible saved embedding batches from a checkpoint file."""
    if not checkpoint_path.exists():
        return [], 0

    try:
        with np.load(checkpoint_path, allow_pickle=False) as data:
            saved_fp = str(data["fingerprint"].item())
            saved_total = int(data["total_rows"].item())
            saved_vectors = data["vectors"].astype(np.float32, copy=False)
    except Exception:
        return [], 0

    if (
        saved_fp != expected_fingerprint
        or saved_total != expected_total
        or saved_vectors.ndim != 2
        or saved_vectors.shape[0] <= 0
        or saved_vectors.shape[0] >= expected_total
    ):
        return [], 0

    completed = int(saved_vectors.shape[0])
    print(f"Resuming from checkpoint: {completed}/{expected_total} rows already embedded.", flush=True)
    return [saved_vectors], completed


def _save_checkpoint(
    checkpoint_path: Path,
    batches: list[np.ndarray],
    fingerprint: str,
    total_rows: int,
) -> None:
    """Persist completed batches atomically so interrupted runs can resume."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    stacked = np.vstack(batches).astype(np.float32, copy=False)
    tmp_path = checkpoint_path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        vectors=stacked,
        fingerprint=np.array(fingerprint),
        total_rows=np.array(total_rows, dtype=np.int64),
    )
    tmp_path.replace(checkpoint_path)


def build_vectors(
    input_csv: Path,
    output_npy: Path,
    batch_size: int = DEFAULT_BATCH_SIZE,
    resume: bool = True,
) -> tuple[int, int]:
    """Embed all reference comments in batches and save them as a .npy matrix."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Reference CSV not found: {input_csv}")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    df = pd.read_csv(input_csv, encoding="utf-8")
    if "text" not in df.columns:
        raise ValueError(f"{input_csv} must contain a 'text' column")

    texts = df["text"].fillna("").astype(str).tolist()
    if not texts:
        raise ValueError(f"{input_csv} contains no rows to embed")

    total_rows = len(texts)
    fingerprint = _texts_fingerprint(texts)
    checkpoint_path = output_npy.with_name(f"{output_npy.stem}.checkpoint.npz")

    if resume:
        batches, start_idx = _load_checkpoint(checkpoint_path, fingerprint, total_rows)
    else:
        batches, start_idx = [], 0

    for start in range(start_idx, total_rows, batch_size):
        end = min(start + batch_size, total_rows)
        batch = texts[start:end]
        batches.append(embed(batch))
        _save_checkpoint(checkpoint_path, batches, fingerprint, total_rows)
        print(f"Embedded {end}/{total_rows} rows...", flush=True)

    vectors = np.vstack(batches).astype(np.float32, copy=False)
    output_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_npy, vectors)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return vectors.shape[0], vectors.shape[1]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for index building."""
    mode = get_active_mode()
    parser = argparse.ArgumentParser(
        description="Build reference embedding matrix for BhashaShield."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_CSV,
        help=f"Input reference comments CSV (default: {DEFAULT_INPUT_CSV})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=VECTOR_OUTPUT_BY_MODE[mode],
        help=f"Output .npy file path (default for EMBED_MODE={mode}: {VECTOR_OUTPUT_BY_MODE[mode]})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Embedding batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any saved checkpoint and rebuild from row 0",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    mode = get_active_mode()
    args = parse_args()
    rows, dim = build_vectors(
        input_csv=args.input,
        output_npy=args.output,
        batch_size=args.batch_size,
        resume=not args.no_resume,
    )
    print(f"EMBED_MODE={mode}: saved {rows} vectors (dim={dim}) to {args.output}")


if __name__ == "__main__":
    main()
