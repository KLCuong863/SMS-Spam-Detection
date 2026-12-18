"""FastAPI service: health, model info, predict, batch, Prometheus metrics, and drift."""

from __future__ import annotations

import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
from fastapi import FastAPI, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from spam_detection import __version__
from spam_detection.drift import extract_single_text_features
from spam_detection.evaluate import spam_proba
from spam_detection.registry import get_production

DEFAULT_MODEL_PATH = "models/model.joblib"
DEFAULT_REQUEST_LOG_PATH = "logs/requests.jsonl"
DEFAULT_DRIFT_REPORT_PATH = "reports/drift_latest.json"
MAX_TEXT_LENGTH = 5000
MAX_BATCH_SIZE = 256

# ---------------------------------------------------------------- Prometheus metrics

PREDICTIONS = Counter(
    "sms_predictions_total",
    "Total number of SMS spam predictions",
    ["label", "model_name"],
)
LATENCY = Histogram(
    "sms_request_latency_seconds",
    "Prediction request latency in seconds",
    ["endpoint"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)
INPUT_CHARS = Histogram(
    "sms_input_chars",
    "Character length of incoming SMS messages (anonymous metadata)",
    buckets=(10, 25, 50, 100, 200, 400, 800, 1600),
)
MODEL_INFO = Gauge(
    "sms_model_info",
    "Currently loaded SMS spam detection model (value=1)",
    ["model_name"],
)
DRIFT_DETECTED = Gauge(
    "sms_drift_detected",
    "1 if latest drift report flagged data or label drift, else 0",
)


# ---------------------------------------------------------------- Schemas


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_name: str


class ModelInfoResponse(BaseModel):
    model_name: str
    threshold: float
    run_id: str | None = None
    registry: dict[str, Any] | None = None


class PredictRequest(BaseModel):
    text: str = Field(
        ..., min_length=1, max_length=MAX_TEXT_LENGTH, examples=["Free entry to win a prize!"]
    )

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace")
        return value


class PredictResponse(BaseModel):
    label: Literal["ham", "spam"]
    spam_probability: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    latency_ms: float = Field(..., ge=0.0)


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        examples=[["Free entry to win a prize!", "Are we still meeting for lunch?"]],
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        for idx, value in enumerate(values):
            if not value.strip():
                raise ValueError(f"texts[{idx}] must not be empty or whitespace")
            if len(value) > MAX_TEXT_LENGTH:
                raise ValueError(f"texts[{idx}] exceeds maximum length of {MAX_TEXT_LENGTH}")
        return values


class BatchPredictionItem(BaseModel):
    label: Literal["ham", "spam"]
    spam_probability: float = Field(..., ge=0.0, le=1.0)


class BatchPredictResponse(BaseModel):
    predictions: list[BatchPredictionItem]
    model_name: str
    latency_ms: float = Field(..., ge=0.0)


# ---------------------------------------------------------------- Helpers


def _resolve_model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))


def _resolve_request_log_path() -> Path | None:
    raw = os.environ.get("REQUEST_LOG_PATH", DEFAULT_REQUEST_LOG_PATH).strip()
    return Path(raw) if raw else None


def _resolve_drift_report_path() -> Path:
    return Path(os.environ.get("DRIFT_REPORT_PATH", DEFAULT_DRIFT_REPORT_PATH))


def _log_anonymous_metadata(
    texts: list[str],
    labels: list[str],
    probas: list[float],
    model_name: str,
) -> None:
    """Append privacy-safe numeric metadata only (never logs raw SMS text)."""
    log_path = _resolve_request_log_path()
    if log_path is None:
        return
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).isoformat(timespec="seconds")
        with log_path.open("a", encoding="utf-8", newline="\n") as fh:
            for text, label, proba in zip(texts, labels, probas, strict=True):
                entry = {
                    "timestamp": ts,
                    **extract_single_text_features(text),
                    "label": label,
                    "spam_probability": round(float(proba), 4),
                    "model_name": model_name,
                }
                fh.write(json.dumps(entry) + "\n")
    except OSError:
        # Logging failure must never break inference requests
        pass


def _sync_drift_gauge() -> dict[str, Any] | None:
    path = _resolve_drift_report_path()
    if not path.exists():
        DRIFT_DETECTED.set(0)
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    DRIFT_DETECTED.set(1 if report.get("drift_detected") else 0)
    return report


# ---------------------------------------------------------------- App & Lifespan


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the trained model artifact once at startup into ``app.state``."""
    model_path = _resolve_model_path()
    if not model_path.exists():
        raise RuntimeError(
            f"Chưa có {model_path}, hãy chạy `python -m spam_detection.train` trước."
        )
    artifact = joblib.load(model_path)
    app.state.artifact = artifact
    app.state.models_dir = model_path.parent
    MODEL_INFO.labels(model_name=artifact["model_name"]).set(1)
    _sync_drift_gauge()
    yield


app = FastAPI(title="SMS Spam Detection API", version=__version__, lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    artifact = request.app.state.artifact
    return HealthResponse(status="ok", model_name=artifact["model_name"])


@app.get("/model", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    artifact = request.app.state.artifact
    reg_entry = get_production(request.app.state.models_dir)
    return ModelInfoResponse(
        model_name=artifact["model_name"],
        threshold=float(artifact["threshold"]),
        run_id=artifact.get("run_id"),
        registry=reg_entry,
    )


@app.get("/metrics")
def metrics() -> Response:
    _sync_drift_gauge()
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/drift")
def drift_status() -> dict[str, Any]:
    report = _sync_drift_gauge()
    if report is None:
        return {"status": "no_report", "drift_detected": False}
    return report


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    t0 = time.perf_counter()
    artifact = request.app.state.artifact
    model_name = artifact["model_name"]
    proba = float(spam_proba(artifact["pipeline"], [req.text])[0])
    label = "spam" if proba >= artifact["threshold"] else "ham"
    elapsed = time.perf_counter() - t0

    PREDICTIONS.labels(label=label, model_name=model_name).inc()
    LATENCY.labels(endpoint="/predict").observe(elapsed)
    INPUT_CHARS.observe(len(req.text))
    _log_anonymous_metadata([req.text], [label], [proba], model_name)

    return PredictResponse(
        label=label,
        spam_probability=round(proba, 4),
        model_name=model_name,
        latency_ms=round(elapsed * 1000, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    t0 = time.perf_counter()
    artifact = request.app.state.artifact
    model_name = artifact["model_name"]
    threshold = artifact["threshold"]
    probas = [float(p) for p in spam_proba(artifact["pipeline"], req.texts)]
    labels = ["spam" if p >= threshold else "ham" for p in probas]
    items = [
        BatchPredictionItem(label=lbl, spam_probability=round(p, 4))
        for lbl, p in zip(labels, probas, strict=True)
    ]
    elapsed = time.perf_counter() - t0

    for text, lbl in zip(req.texts, labels, strict=True):
        PREDICTIONS.labels(label=lbl, model_name=model_name).inc()
        INPUT_CHARS.observe(len(text))
    LATENCY.labels(endpoint="/predict/batch").observe(elapsed)
    _log_anonymous_metadata(req.texts, labels, probas, model_name)

    return BatchPredictResponse(
        predictions=items,
        model_name=model_name,
        latency_ms=round(elapsed * 1000, 2),
    )
