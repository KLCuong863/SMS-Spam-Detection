"""FastAPI service: ``POST /predict`` returns the predicted label and P(spam)."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Annotated, Literal

import joblib
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from spam_detection import __version__
from spam_detection.evaluate import spam_proba

DEFAULT_MODEL_PATH = "models/model.joblib"


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, examples=["Free entry to win a prize!"])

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


@lru_cache(maxsize=1)
def load_artifact() -> dict:
    path = os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at '{path}'. Train it first: python -m spam_detection.train"
        )
    return joblib.load(path)


def get_artifact() -> dict:
    try:
        return load_artifact()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


ArtifactDep = Annotated[dict, Depends(get_artifact)]

app = FastAPI(title="SMS Spam Detection API", version=__version__)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, artifact: ArtifactDep) -> PredictResponse:
    proba = float(spam_proba(artifact["pipeline"], [req.text])[0])
    label = "spam" if proba >= artifact["threshold"] else "ham"
    return PredictResponse(label=label, spam_probability=proba, model_name=artifact["model_name"])
