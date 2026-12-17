"""FastAPI application for BhashaShield (stateless, no server-side message logging)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from app.search import SearchIndex

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = PROJECT_ROOT / "web"

_search_index: SearchIndex | None = None


class AnalyzeRequest(BaseModel):
    """Input payload for checking a single message."""

    message: str = Field(..., min_length=1, max_length=5000)
    explanation_language: str = Field(default="English")
    sender: str | None = Field(default=None, max_length=120)
    recent_results: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("message")
    @classmethod
    def validate_non_empty_message(cls, value: str) -> str:
        """Ensure message has non-whitespace content."""
        if not value.strip():
            raise ValueError("message must not be empty")
        return value

    @field_validator("sender")
    @classmethod
    def normalize_sender(cls, value: str | None) -> str | None:
        """Normalize blank sender values to None."""
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class SenderAlertStatus(BaseModel):
    """Sliding-window sender alert summary computed from client-supplied history."""

    triggered: bool
    flagged_count: int
    window_size: int
    threshold: int


class AnalyzeResponse(BaseModel):
    """Structured analysis result without echoing or storing user text."""

    result: str
    score: float
    max_similarity: float
    top_k: int
    abusive_neighbors: int
    non_abusive_neighbors: int
    is_flagged: bool
    explanation: str | None
    replies: list[str]
    phrase_similarity: float | None
    matched_category: str | None
    explanation_language: str
    sender_alert: SenderAlertStatus


def get_index() -> SearchIndex:
    """Return the loaded SearchIndex instance, initializing on demand if needed."""
    global _search_index
    if _search_index is None:
        _search_index = SearchIndex()
    return _search_index


def compute_sender_alert(
    sender: str | None,
    current_result: str,
    recent_results: list[str],
    config: dict[str, Any],
) -> SenderAlertStatus:
    """Evaluate whether a sender reached the flagged threshold within the rolling window."""
    window_size = int(config["sender_alert_window"])
    threshold = int(config["sender_alert_threshold"])
    flagged_set = set(config["flagged_results"])

    if not sender or window_size <= 0:
        return SenderAlertStatus(
            triggered=False,
            flagged_count=0,
            window_size=window_size,
            threshold=threshold,
        )

    prior = recent_results[-(window_size - 1) :] if window_size > 1 else []
    window_results = [*prior, current_result]
    flagged_count = sum(1 for item in window_results if item in flagged_set)

    return SenderAlertStatus(
        triggered=flagged_count >= threshold,
        flagged_count=flagged_count,
        window_size=window_size,
        threshold=threshold,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload the similarity index once at server startup."""
    get_index()
    yield


app = FastAPI(
    title="BhashaShield",
    description="Multilingual abusive-comment similarity checker powered by Param 2 Embedding.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(ValueError)
async def value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
    """Return clean 400 errors without echoing user input."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/api/health")
def health() -> dict[str, Any]:
    """Readiness check reporting active mode and reference vector count."""
    index = get_index()
    return {
        "status": "ok",
        "embed_mode": index.embed_mode,
        "reference_count": int(index.vectors.shape[0]),
        "phrase_bank_count": len(index.phrase_entries),
    }


@app.get("/api/config")
def public_config() -> dict[str, Any]:
    """Expose public threshold configuration from config.json for the UI."""
    index = get_index()
    cfg = index.config
    return {
        "embed_mode": index.embed_mode,
        "top_k": int(cfg["top_k"]),
        "similarity_power": float(cfg.get("similarity_power", 1.0)),
        "likely_hurtful_threshold": float(cfg["likely_hurtful_threshold"]),
        "unclear_threshold": float(cfg["unclear_threshold"]),
        "phrase_bank_min_similarity": float(cfg["phrase_bank_min_similarity"]),
        "sender_alert_window": int(cfg["sender_alert_window"]),
        "sender_alert_threshold": int(cfg["sender_alert_threshold"]),
        "flagged_results": list(cfg["flagged_results"]),
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_message(payload: AnalyzeRequest) -> AnalyzeResponse:
    """Score a message against the reference index without saving or logging it."""
    index = get_index()
    try:
        analysis = index.analyze(
            message=payload.message,
            explanation_language=payload.explanation_language,
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=502,
            detail="Embedding service request failed. Check API connectivity and configuration.",
        ) from exc

    flagged_set = set(index.config["flagged_results"])
    is_flagged = analysis["result"] in flagged_set
    sender_alert = compute_sender_alert(
        sender=payload.sender,
        current_result=analysis["result"],
        recent_results=payload.recent_results,
        config=index.config,
    )

    return AnalyzeResponse(
        result=analysis["result"],
        score=analysis["score"],
        max_similarity=analysis["max_similarity"],
        top_k=analysis["top_k"],
        abusive_neighbors=analysis["abusive_neighbors"],
        non_abusive_neighbors=analysis["non_abusive_neighbors"],
        is_flagged=is_flagged,
        explanation=analysis["explanation"],
        replies=analysis["replies"],
        phrase_similarity=analysis["phrase_similarity"],
        matched_category=analysis["matched_category"],
        explanation_language=analysis["explanation_language"],
        sender_alert=sender_alert,
    )


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/style.css")
def serve_stylesheet() -> Any:
    """Serve stylesheet at root-relative path as well as /static/style.css."""
    css_file = WEB_DIR / "style.css"
    if not css_file.exists():
        raise HTTPException(status_code=404, detail="style.css not found")
    return FileResponse(css_file, media_type="text/css")


@app.get("/app.js")
def serve_script() -> Any:
    """Serve frontend script at root-relative path as well as /static/app.js."""
    js_file = WEB_DIR / "app.js"
    if not js_file.exists():
        raise HTTPException(status_code=404, detail="app.js not found")
    return FileResponse(js_file, media_type="application/javascript")


@app.get("/")
def serve_index() -> Any:
    """Serve the frontend entry page once web/index.html exists."""
    index_file = WEB_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {
        "service": "BhashaShield API",
        "docs": "/docs",
        "health": "/api/health",
    }
