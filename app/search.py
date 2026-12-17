"""Nearest-neighbor similarity scoring and phrase-bank lookup for BhashaShield."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from app.embed import embed

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
DEFAULT_REFERENCE_CSV = PROJECT_ROOT / "data" / "reference_comments.csv"
DEFAULT_PHRASE_BANK_PATH = PROJECT_ROOT / "data" / "phrase_bank.json"
VECTOR_PATHS_BY_MODE: dict[str, Path] = {
    "mock": PROJECT_ROOT / "data" / "vectors_mock.npy",
    "api": PROJECT_ROOT / "data" / "vectors_api.npy",
}

RESULT_LIKELY_HURTFUL = "Likely hurtful"
RESULT_UNCLEAR = "Unclear"
RESULT_NO_MATCH = "No match"


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load scoring and alert thresholds from the single config file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config file: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    required_keys = {
        "top_k",
        "min_neighbor_similarity",
        "likely_hurtful_threshold",
        "unclear_threshold",
        "phrase_bank_min_similarity",
        "sender_alert_window",
        "sender_alert_threshold",
        "flagged_results",
    }
    missing = sorted(required_keys - set(config.keys()))
    if missing:
        raise ValueError(f"Config {config_path} missing required keys: {missing}")

    if config["unclear_threshold"] > config["likely_hurtful_threshold"]:
        raise ValueError("unclear_threshold must be <= likely_hurtful_threshold")
    if int(config["top_k"]) <= 0:
        raise ValueError("top_k must be positive")
    if float(config.get("similarity_power", 1.0)) <= 0.0:
        raise ValueError("similarity_power must be positive")
    return config


def normalize_explanation_language(language: str | None) -> str:
    """Normalize explanation language input to 'en' or 'hi'."""
    value = (language or "en").strip().lower()
    if value in {"hi", "hindi"}:
        return "hi"
    if value in {"en", "english"}:
        return "en"
    raise ValueError(
        f"Unsupported explanation language: {language!r}. Expected 'Hindi' or 'English'."
    )


def get_active_vectors_path() -> tuple[str, Path]:
    """Return (embed_mode, vector_file_path) keeping mock and real vectors separate."""
    mode = os.getenv("EMBED_MODE", "mock").strip().lower()
    if mode not in VECTOR_PATHS_BY_MODE:
        raise ValueError(f"Unsupported EMBED_MODE: {mode!r}. Expected 'mock' or 'api'.")
    return mode, VECTOR_PATHS_BY_MODE[mode]


@dataclass(frozen=True)
class PhraseEntry:
    """Validated non-empty phrase-bank item."""

    id: str
    language: str
    phrase: str
    category: str
    explanation_en: str
    explanation_hi: str
    replies_en: list[str]
    replies_hi: list[str]


def load_phrase_bank(
    phrase_bank_path: Path = DEFAULT_PHRASE_BANK_PATH,
) -> list[PhraseEntry]:
    """Load populated phrase-bank entries, ignoring empty template examples."""
    if not phrase_bank_path.exists():
        return []

    with phrase_bank_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    raw_entries = payload.get("entries", [])
    entries: list[PhraseEntry] = []
    for item in raw_entries:
        phrase = str(item.get("phrase", "")).strip()
        if not phrase:
            continue
        entries.append(
            PhraseEntry(
                id=str(item.get("id", "")).strip(),
                language=str(item.get("language", "")).strip(),
                phrase=phrase,
                category=str(item.get("category", "")).strip(),
                explanation_en=str(item.get("explanation_en", "")).strip(),
                explanation_hi=str(item.get("explanation_hi", "")).strip(),
                replies_en=[str(r) for r in item.get("replies_en", []) if str(r).strip()],
                replies_hi=[str(r) for r in item.get("replies_hi", []) if str(r).strip()],
            )
        )
    return entries


class SearchIndex:
    """In-memory similarity search index over reference comments and phrase bank."""

    def __init__(
        self,
        reference_csv: Path = DEFAULT_REFERENCE_CSV,
        vectors_path: Path | None = None,
        phrase_bank_path: Path = DEFAULT_PHRASE_BANK_PATH,
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        self.config = load_config(config_path)
        self.embed_mode, default_vectors_path = get_active_vectors_path()
        self.vectors_path = vectors_path or default_vectors_path

        if not reference_csv.exists():
            raise FileNotFoundError(f"Reference CSV not found: {reference_csv}")
        if not self.vectors_path.exists():
            raise FileNotFoundError(
                f"Vector index not found for EMBED_MODE={self.embed_mode!r}: "
                f"{self.vectors_path}. Run scripts/build_index.py first."
            )

        ref_df = pd.read_csv(reference_csv, encoding="utf-8")
        if "label" not in ref_df.columns:
            raise ValueError(f"{reference_csv} missing required 'label' column")

        self.labels = ref_df["label"].to_numpy(dtype=np.int64)
        self.vectors = np.load(self.vectors_path).astype(np.float32, copy=False)

        if self.vectors.ndim != 2 or self.vectors.shape[0] != len(self.labels):
            raise ValueError(
                f"Vector matrix shape {self.vectors.shape} does not match "
                f"{len(self.labels)} reference rows"
            )

        self.phrase_entries = load_phrase_bank(phrase_bank_path)
        if self.phrase_entries:
            self.phrase_vectors = embed([entry.phrase for entry in self.phrase_entries])
        else:
            self.phrase_vectors = np.empty((0, self.vectors.shape[1]), dtype=np.float32)

    def _classify_score(self, score: float, max_similarity: float, total_weight: float) -> str:
        """Map similarity-weighted abusive share to the configured verdict."""
        min_sim = float(self.config["min_neighbor_similarity"])
        if total_weight <= 0.0 or max_similarity < min_sim:
            return RESULT_NO_MATCH
        if score >= float(self.config["likely_hurtful_threshold"]):
            return RESULT_LIKELY_HURTFUL
        if score >= float(self.config["unclear_threshold"]):
            return RESULT_UNCLEAR
        return RESULT_NO_MATCH

    def _match_phrase_bank(
        self, query_vec: np.ndarray, lang_code: str
    ) -> dict[str, Any]:
        """Find the closest phrase-bank explanation and replies if above threshold."""
        empty_match: dict[str, Any] = {
            "explanation": None,
            "replies": [],
            "phrase_similarity": None,
            "matched_category": None,
        }
        if len(self.phrase_entries) == 0 or float(np.linalg.norm(query_vec)) == 0.0:
            return empty_match

        sims = self.phrase_vectors @ query_vec
        best_idx = int(np.argmax(sims))
        best_sim = float(sims[best_idx])
        if best_sim < float(self.config["phrase_bank_min_similarity"]):
            return empty_match

        entry = self.phrase_entries[best_idx]
        if lang_code == "hi":
            explanation = entry.explanation_hi or entry.explanation_en or None
            replies = entry.replies_hi or entry.replies_en
        else:
            explanation = entry.explanation_en or entry.explanation_hi or None
            replies = entry.replies_en or entry.replies_hi

        return {
            "explanation": explanation,
            "replies": list(replies),
            "phrase_similarity": round(best_sim, 4),
            "matched_category": entry.category or None,
        }

    def score_vector(
        self, query_vec: np.ndarray, explanation_language: str = "en"
    ) -> dict[str, Any]:
        """Score a single normalized query embedding against the reference index."""
        lang_code = normalize_explanation_language(explanation_language)
        q = np.asarray(query_vec, dtype=np.float32)
        if q.shape != (self.vectors.shape[1],):
            raise ValueError(
                f"Expected query vector of shape ({self.vectors.shape[1]},), got {q.shape}"
            )

        if float(np.linalg.norm(q)) == 0.0:
            return {
                "result": RESULT_NO_MATCH,
                "score": 0.0,
                "max_similarity": 0.0,
                "top_k": int(self.config["top_k"]),
                "abusive_neighbors": 0,
                "non_abusive_neighbors": 0,
                "explanation": None,
                "replies": [],
                "phrase_similarity": None,
                "matched_category": None,
                "explanation_language": lang_code,
            }

        sims = self.vectors @ q
        k = min(int(self.config["top_k"]), len(sims))
        candidate_idx = np.argpartition(sims, -k)[-k:]
        ordered_idx = candidate_idx[np.argsort(sims[candidate_idx])[::-1]]

        top_sims = sims[ordered_idx]
        top_labels = self.labels[ordered_idx]

        # Clip negative similarities and raise to similarity_power so closer matches weigh more.
        power = float(self.config.get("similarity_power", 1.0))
        weights = np.maximum(top_sims, 0.0) ** power
        total_weight = float(np.sum(weights))
        abusive_mask = top_labels == 0

        score = float(np.sum(weights[abusive_mask]) / total_weight) if total_weight > 0.0 else 0.0
        max_sim = float(top_sims[0])
        result = self._classify_score(score, max_sim, total_weight)

        phrase_match = self._match_phrase_bank(q, lang_code)
        phrase_verdict_sim = float(
            self.config.get("phrase_bank_verdict_similarity", 0.75)
        )
        if (
            phrase_match["phrase_similarity"] is not None
            and phrase_match["phrase_similarity"] >= phrase_verdict_sim
        ):
            result = RESULT_LIKELY_HURTFUL

        abusive_count = int(np.sum(abusive_mask))

        return {
            "result": result,
            "score": round(score, 4),
            "max_similarity": round(max_sim, 4),
            "top_k": k,
            "abusive_neighbors": abusive_count,
            "non_abusive_neighbors": k - abusive_count,
            "explanation": phrase_match["explanation"],
            "replies": phrase_match["replies"],
            "phrase_similarity": phrase_match["phrase_similarity"],
            "matched_category": phrase_match["matched_category"],
            "explanation_language": lang_code,
        }

    def analyze(self, message: str, explanation_language: str = "en") -> dict[str, Any]:
        """Embed one message and return similarity verdict, score, and phrase match."""
        lang_code = normalize_explanation_language(explanation_language)
        if not message or not message.strip():
            raise ValueError("message must not be empty")

        query_vec = embed([message])[0]
        return self.score_vector(query_vec, explanation_language=lang_code)
