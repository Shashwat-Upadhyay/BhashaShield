"""Text embedding interface for BhashaShield (mock and future Param 2 API)."""

from __future__ import annotations

import hashlib
import os
import struct
import time
from typing import Sequence

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

_MOCK_DIM = 512
_NGRAM_SIZES = (3, 4, 5)
_DEFAULT_PARAM2_MODEL = "param2-embedding"
_DEFAULT_API_BATCH_SIZE = 128
_DEFAULT_API_TIMEOUT_SECONDS = 60.0
_MAX_API_RETRIES = 5
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _get_embed_mode() -> str:
    mode = os.getenv("EMBED_MODE", "mock").strip().lower()
    if mode not in {"mock", "api"}:
        raise ValueError(f"Unsupported EMBED_MODE: {mode!r}. Expected 'mock' or 'api'.")
    return mode


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization returning float32 vectors."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array of embeddings, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


def _hash_ngram(ngram: str) -> tuple[int, float]:
    """Deterministically map a character n-gram to a bucket index and sign."""
    digest = hashlib.blake2b(ngram.encode("utf-8"), digest_size=8).digest()
    value = struct.unpack("<Q", digest)[0]
    index = value % _MOCK_DIM
    sign = 1.0 if ((value >> 63) & 1) == 0 else -1.0
    return index, sign


def _embed_mock(list_of_texts: Sequence[str]) -> np.ndarray:
    """Pipeline-testing mock embedder using signed hashed character n-grams."""
    if not list_of_texts:
        return np.empty((0, _MOCK_DIM), dtype=np.float32)

    matrix = np.zeros((len(list_of_texts), _MOCK_DIM), dtype=np.float32)
    for row_idx, raw_text in enumerate(list_of_texts):
        normalized = " ".join(str(raw_text).casefold().split())
        if not normalized:
            continue

        padded = f" {normalized} "
        has_ngram = False
        for n in _NGRAM_SIZES:
            if len(padded) < n:
                continue
            has_ngram = True
            for i in range(len(padded) - n + 1):
                col_idx, sign = _hash_ngram(padded[i : i + n])
                matrix[row_idx, col_idx] += sign

        if not has_ngram:
            for ch in normalized:
                col_idx, sign = _hash_ngram(ch)
                matrix[row_idx, col_idx] += sign

    return _l2_normalize(matrix)


def _parse_api_embeddings(payload: dict, expected_count: int) -> np.ndarray:
    """Extract and order embedding vectors from an OpenAI-compatible response."""
    items = payload.get("data")
    if not isinstance(items, list):
        raise ValueError(f"Unexpected embedding API response: missing 'data' list ({payload!r})")
    if len(items) != expected_count:
        raise ValueError(
            f"Embedding API returned {len(items)} vectors for {expected_count} inputs"
        )

    indexed_items = [
        (item.get("index", pos), item["embedding"])
        for pos, item in enumerate(items)
    ]
    indexed_items.sort(key=lambda pair: pair[0])
    return np.asarray([vec for _, vec in indexed_items], dtype=np.float32)


def _post_embedding_batch(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    model: str,
    batch_inputs: list[str],
) -> np.ndarray:
    """Send one embedding batch with bounded retries on transient failures."""
    payload = {"model": model, "input": batch_inputs}
    last_error: Exception | None = None

    for attempt in range(1, _MAX_API_RETRIES + 1):
        try:
            response = client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = exc
            if attempt < _MAX_API_RETRIES:
                time.sleep(2 ** (attempt - 1))
                continue
            raise RuntimeError(f"Param 2 Embedding API request failed: {exc}") from exc

        if response.status_code in _RETRYABLE_STATUS_CODES and attempt < _MAX_API_RETRIES:
            time.sleep(2 ** (attempt - 1))
            continue

        if response.is_error:
            body_preview = response.text[:300]
            raise RuntimeError(
                f"Param 2 Embedding API returned HTTP {response.status_code}: {body_preview}"
            )

        return _parse_api_embeddings(response.json(), len(batch_inputs))

    raise RuntimeError(f"Param 2 Embedding API request failed: {last_error}")


def _embed_api(list_of_texts: Sequence[str]) -> np.ndarray:
    """Embed texts with the Param 2 OpenAI-compatible Embedding API."""
    if not list_of_texts:
        return np.empty((0, 0), dtype=np.float32)

    url = os.getenv("PARAM2_EMBED_URL", "").strip()
    api_key = os.getenv("PARAM2_API_KEY", "").strip()
    model = os.getenv("PARAM2_MODEL", _DEFAULT_PARAM2_MODEL).strip() or _DEFAULT_PARAM2_MODEL

    if not url:
        raise ValueError("PARAM2_EMBED_URL must be set when EMBED_MODE='api'.")
    if not api_key:
        raise ValueError("PARAM2_API_KEY must be set when EMBED_MODE='api'.")

    raw_batch_size = os.getenv("PARAM2_BATCH_SIZE", str(_DEFAULT_API_BATCH_SIZE)).strip()
    batch_size = int(raw_batch_size)
    if batch_size <= 0:
        raise ValueError("PARAM2_BATCH_SIZE must be positive")

    sanitized = [str(text) if str(text) else " " for text in list_of_texts]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    batches: list[np.ndarray] = []
    with httpx.Client(timeout=_DEFAULT_API_TIMEOUT_SECONDS) as client:
        for start in range(0, len(sanitized), batch_size):
            batch_inputs = sanitized[start : start + batch_size]
            batches.append(_post_embedding_batch(client, url, headers, model, batch_inputs))

    return _l2_normalize(np.vstack(batches))


def embed(list_of_texts: Sequence[str]) -> np.ndarray:
    """Embed a sequence of texts into an L2-normalized 2D float32 NumPy array."""
    texts = list(list_of_texts)
    mode = _get_embed_mode()
    if mode == "mock":
        return _embed_mock(texts)
    return _embed_api(texts)
