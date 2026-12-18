"""FastAPI service: ``GET /health``, ``POST /predict``, and ``POST /predict/batch``."""

from __future__ import annotations

import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, field_validator

from spam_detection import __version__
from spam_detection.evaluate import spam_proba

DEFAULT_MODEL_PATH = "models/model.joblib"
MAX_TEXT_LENGTH = 5000
MAX_BATCH_SIZE = 256


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_name: str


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


def _resolve_model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the trained model artifact once at startup into ``app.state``."""
    model_path = _resolve_model_path()
    if not model_path.exists():
        raise RuntimeError(
            f"Chưa có {model_path}, hãy chạy `python -m spam_detection.train` trước."
        )
    app.state.artifact = joblib.load(model_path)
    yield


app = FastAPI(title="SMS Spam Detection API", version=__version__, lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    artifact = request.app.state.artifact
    return HealthResponse(status="ok", model_name=artifact["model_name"])


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    t0 = time.perf_counter()
    artifact = request.app.state.artifact
    proba = float(spam_proba(artifact["pipeline"], [req.text])[0])
    label = "spam" if proba >= artifact["threshold"] else "ham"
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return PredictResponse(
        label=label,
        spam_probability=round(proba, 4),
        model_name=artifact["model_name"],
        latency_ms=latency_ms,
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    t0 = time.perf_counter()
    artifact = request.app.state.artifact
    threshold = artifact["threshold"]
    probas = spam_proba(artifact["pipeline"], req.texts)
    items = [
        BatchPredictionItem(
            label="spam" if float(p) >= threshold else "ham",
            spam_probability=round(float(p), 4),
        )
        for p in probas
    ]
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    return BatchPredictResponse(
        predictions=items,
        model_name=artifact["model_name"],
        latency_ms=latency_ms,
    )
