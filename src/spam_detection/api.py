"""FastAPI service: 3-class SMS classification, hot-reload, Prometheus metrics & auto-drift."""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import joblib
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from spam_detection import LABELS, __version__
from spam_detection.drift import (
    FEATURE_COLUMNS,
    extract_single_text_features,
    read_drift_history,
)
from spam_detection.drift_monitor import AutoDriftMonitor, DriftMonitorConfig
from spam_detection.evaluate import predict_proba_matrix, predict_with_threshold, threat_proba
from spam_detection.registry import get_production

DEFAULT_MODEL_PATH = "models/model.joblib"
DEFAULT_REQUEST_LOG_PATH = "logs/requests.jsonl"
DEFAULT_DRIFT_REPORT_PATH = "reports/drift_latest.json"
MAX_TEXT_LENGTH = 5000
MAX_BATCH_SIZE = 256

LabelLiteral = Literal["ham", "spam", "smishing"]

# ---------------------------------------------------------------- Prometheus metrics

PREDICTIONS = Counter(
    "sms_predictions_total",
    "Total number of SMS predictions by class",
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
    "Currently loaded SMS detection model (value=1)",
    ["model_name"],
)
DRIFT_DETECTED = Gauge(
    "sms_drift_detected",
    "1 if latest drift report flagged data or label drift, else 0",
)
FEATURE_DRIFT_DETECTED = Gauge(
    "sms_feature_drift_detected",
    "1 if latest drift report flagged KS feature drift, else 0",
)
LABEL_SHIFT_DETECTED = Gauge(
    "sms_label_shift_detected",
    "1 if latest drift report flagged Chi-square 3-class label shift, else 0",
)
DRIFT_SHARE = Gauge(
    "sms_drift_share",
    "Fraction of monitored numeric SMS features showing KS drift (0.0 to 1.0)",
)
DRIFT_FEATURE_PVALUE = Gauge(
    "sms_drift_feature_pvalue",
    "Latest two-sample KS p-value per anonymous SMS feature",
    ["feature"],
)
DRIFT_FEATURE_KS_STAT = Gauge(
    "sms_drift_feature_ks_stat",
    "Latest two-sample KS statistic per anonymous SMS feature",
    ["feature"],
)
LABEL_SHIFT_PVALUE = Gauge(
    "sms_label_shift_pvalue",
    "Latest Chi-square p-value for 3-class predicted label shift",
)
DRIFT_WINDOW_SAMPLES = Gauge(
    "sms_drift_window_samples",
    "Number of recent request samples evaluated in the latest drift check",
)
DRIFT_LAST_CHECK_TS = Gauge(
    "sms_drift_last_check_timestamp_seconds",
    "Unix epoch timestamp (seconds) of the latest drift check",
)
DRIFT_CHECKS_TOTAL = Counter(
    "sms_drift_checks_total",
    "Total drift check executions by trigger and status",
    ["trigger", "status"],
)

# ---------------------------------------------------------------- Schemas


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_name: str
    labels: list[str]


class ModelInfoResponse(BaseModel):
    model_name: str
    labels: list[str]
    threshold: float
    run_id: str | None = None
    data_fingerprint: str | None = None
    registry: dict[str, Any] | None = None


class ReloadResponse(BaseModel):
    status: Literal["reloaded"]
    model_name: str
    run_id: str | None = None
    threshold: float


class DriftHistoryResponse(BaseModel):
    count: int
    entries: list[dict[str, Any]]


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_LENGTH,
        examples=["URGENT! Verify your bank account now at http://bit.ly/verify"],
    )

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace")
        return value


class PredictResponse(BaseModel):
    label: LabelLiteral
    confidence: float = Field(..., ge=0.0, le=1.0)
    threat_probability: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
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
    label: LabelLiteral
    confidence: float = Field(..., ge=0.0, le=1.0)
    threat_probability: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]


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


def _load_artifact_into_state(app_instance: FastAPI, model_path: Path) -> dict[str, Any]:
    if not model_path.exists():
        raise RuntimeError(
            f"Chưa có {model_path}, hãy chạy `python -m spam_detection.train` trước."
        )
    artifact = joblib.load(model_path)
    app_instance.state.artifact = artifact
    app_instance.state.models_dir = model_path.parent
    MODEL_INFO.labels(model_name=artifact["model_name"]).set(1)
    return artifact


def _log_anonymous_metadata(
    texts: list[str],
    labels: list[str],
    threat_probas: list[float],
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
            for text, label, t_proba in zip(texts, labels, threat_probas, strict=True):
                entry = {
                    "timestamp": ts,
                    **extract_single_text_features(text),
                    "label": label,
                    "threat_probability": round(float(t_proba), 4),
                    "model_name": model_name,
                }
                fh.write(json.dumps(entry) + "\n")
    except OSError:
        # Logging failure must never break inference requests
        pass


def _apply_drift_report_to_metrics(report: dict[str, Any] | None) -> None:
    """Synchronize all drift Prometheus gauges from a drift report dict."""
    if report is None:
        DRIFT_DETECTED.set(0)
        FEATURE_DRIFT_DETECTED.set(0)
        LABEL_SHIFT_DETECTED.set(0)
        DRIFT_SHARE.set(0.0)
        DRIFT_WINDOW_SAMPLES.set(0)
        return

    feat = report.get("feature_drift") or {}
    label = report.get("label_shift") or {}

    DRIFT_DETECTED.set(1 if report.get("drift_detected") else 0)
    FEATURE_DRIFT_DETECTED.set(1 if feat.get("drift_detected") else 0)
    LABEL_SHIFT_DETECTED.set(1 if label.get("shift_detected") else 0)
    DRIFT_SHARE.set(float(feat.get("drift_share", 0.0) or 0.0))
    DRIFT_WINDOW_SAMPLES.set(int(report.get("n_current", 0) or 0))

    raw_ts = report.get("timestamp")
    if isinstance(raw_ts, str):
        try:
            DRIFT_LAST_CHECK_TS.set(datetime.fromisoformat(raw_ts).timestamp())
        except ValueError:
            pass

    feat_map = feat.get("features") or {}
    for col in FEATURE_COLUMNS:
        col_info = feat_map.get(col)
        if isinstance(col_info, dict):
            if col_info.get("p_value") is not None:
                DRIFT_FEATURE_PVALUE.labels(feature=col).set(float(col_info["p_value"]))
            if col_info.get("statistic") is not None:
                DRIFT_FEATURE_KS_STAT.labels(feature=col).set(float(col_info["statistic"]))

    if label.get("p_value") is not None:
        LABEL_SHIFT_PVALUE.set(float(label["p_value"]))


def _sync_drift_gauge() -> dict[str, Any] | None:
    """Read latest drift report safely from disk and update Prometheus gauges."""
    path = _resolve_drift_report_path()
    if not path.exists():
        _apply_drift_report_to_metrics(None)
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(report, dict):
        return None
    _apply_drift_report_to_metrics(report)
    return report


def _score_texts(artifact: dict[str, Any], texts: list[str]) -> list[BatchPredictionItem]:
    proba_mat = predict_proba_matrix(artifact["pipeline"], texts)
    labels = predict_with_threshold(proba_mat, threshold=float(artifact["threshold"]))
    threats = threat_proba(proba_mat)

    items: list[BatchPredictionItem] = []
    for row_probs, lbl, t_prob in zip(proba_mat, labels, threats, strict=True):
        prob_map = {name: round(float(val), 4) for name, val in zip(LABELS, row_probs, strict=True)}
        lbl_str = str(lbl)
        items.append(
            BatchPredictionItem(
                label=lbl_str,  # type: ignore[arg-type]
                confidence=prob_map[lbl_str],
                threat_probability=round(float(t_prob), 4),
                probabilities=prob_map,
            )
        )
    return items


# ---------------------------------------------------------------- App & Lifespan


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model artifact once at startup and manage the background AutoDriftMonitor."""
    _load_artifact_into_state(app, _resolve_model_path())

    monitor_cfg = DriftMonitorConfig.from_env_and_config()
    monitor = AutoDriftMonitor(
        monitor_cfg,
        get_model_run_id=lambda: app.state.artifact.get("run_id"),
        on_report=_apply_drift_report_to_metrics,
        on_check_event=lambda trigger, status: DRIFT_CHECKS_TOTAL.labels(
            trigger=trigger, status=status
        ).inc(),
    )
    app.state.drift_monitor = monitor
    _sync_drift_gauge()
    await monitor.start()
    try:
        yield
    finally:
        await monitor.stop()


app = FastAPI(title="SMS Spam & Smishing Detection API", version=__version__, lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    artifact = request.app.state.artifact
    return HealthResponse(
        status="ok",
        model_name=artifact["model_name"],
        labels=list(artifact.get("labels", LABELS)),
    )


@app.get("/model", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    artifact = request.app.state.artifact
    reg_entry = get_production(request.app.state.models_dir)
    return ModelInfoResponse(
        model_name=artifact["model_name"],
        labels=list(artifact.get("labels", LABELS)),
        threshold=float(artifact["threshold"]),
        run_id=artifact.get("run_id"),
        data_fingerprint=artifact.get("data_fingerprint"),
        registry=reg_entry,
    )


@app.post("/reload", response_model=ReloadResponse)
def reload_model(request: Request) -> ReloadResponse:
    """Hot-reload ``MODEL_PATH`` without restarting the API container."""
    model_path = _resolve_model_path()
    if not model_path.exists():
        raise HTTPException(status_code=503, detail=f"Model artifact not found at {model_path}")
    artifact = _load_artifact_into_state(request.app, model_path)
    monitor: AutoDriftMonitor | None = getattr(request.app.state, "drift_monitor", None)
    if monitor is not None:
        monitor.request_refresh(trigger="reload", force=True)
    return ReloadResponse(
        status="reloaded",
        model_name=artifact["model_name"],
        run_id=artifact.get("run_id"),
        threshold=float(artifact["threshold"]),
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


@app.post("/drift/check")
async def trigger_drift_check(
    request: Request,
    force: bool = Query(default=True, description="Bypass cooldown and no-change skip when true"),
) -> dict[str, Any]:
    """Run an immediate drift check and refresh report, history, and Prometheus gauges."""
    monitor: AutoDriftMonitor = request.app.state.drift_monitor
    if monitor.config.log_path is None:
        return {"status": "logging_disabled", "drift_detected": False}
    report = await asyncio.to_thread(monitor.run_once, trigger="manual", force=force)
    if report is not None:
        return report
    existing = _sync_drift_gauge()
    if existing is not None:
        return existing
    return {"status": "skipped", "drift_detected": False}


@app.get("/drift/history", response_model=DriftHistoryResponse)
def drift_history(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
) -> DriftHistoryResponse:
    """Return compact recent drift check history (privacy-safe, 0% raw SMS)."""
    monitor: AutoDriftMonitor = request.app.state.drift_monitor
    if monitor.config.history_path is None:
        return DriftHistoryResponse(count=0, entries=[])
    entries = read_drift_history(monitor.config.history_path, limit=limit)
    return DriftHistoryResponse(count=len(entries), entries=entries)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    t0 = time.perf_counter()
    artifact = request.app.state.artifact
    model_name = artifact["model_name"]
    item = _score_texts(artifact, [req.text])[0]
    elapsed = time.perf_counter() - t0

    PREDICTIONS.labels(label=item.label, model_name=model_name).inc()
    LATENCY.labels(endpoint="/predict").observe(elapsed)
    INPUT_CHARS.observe(len(req.text))
    _log_anonymous_metadata([req.text], [item.label], [item.threat_probability], model_name)

    monitor: AutoDriftMonitor | None = getattr(request.app.state, "drift_monitor", None)
    if monitor is not None:
        monitor.notify_predictions(1)

    return PredictResponse(
        label=item.label,
        confidence=item.confidence,
        threat_probability=item.threat_probability,
        probabilities=item.probabilities,
        model_name=model_name,
        latency_ms=round(elapsed * 1000, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    t0 = time.perf_counter()
    artifact = request.app.state.artifact
    model_name = artifact["model_name"]
    items = _score_texts(artifact, req.texts)
    elapsed = time.perf_counter() - t0

    for text, item in zip(req.texts, items, strict=True):
        PREDICTIONS.labels(label=item.label, model_name=model_name).inc()
        INPUT_CHARS.observe(len(text))
    LATENCY.labels(endpoint="/predict/batch").observe(elapsed)
    _log_anonymous_metadata(
        req.texts,
        [item.label for item in items],
        [item.threat_probability for item in items],
        model_name,
    )

    monitor: AutoDriftMonitor | None = getattr(request.app.state, "drift_monitor", None)
    if monitor is not None:
        monitor.notify_predictions(len(req.texts))

    return BatchPredictResponse(
        predictions=items,
        model_name=model_name,
        latency_ms=round(elapsed * 1000, 2),
    )
