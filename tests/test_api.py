import json

import joblib
import pytest
from fastapi.testclient import TestClient

from spam_detection import LABELS
from spam_detection.api import MAX_BATCH_SIZE, app


@pytest.fixture
def client(trained_pipeline, cfg, tmp_path, monkeypatch):
    """Create isolated temporary model, request log, and drift paths for 3-class API tests."""
    model_path = tmp_path / "model.joblib"
    log_path = tmp_path / "requests.jsonl"
    drift_path = tmp_path / "drift_latest.json"
    joblib.dump(
        {
            "pipeline": trained_pipeline,
            "model_name": "logreg",
            "labels": list(LABELS),
            "threshold": cfg.threshold,
            "run_id": "logreg_test",
            "data_fingerprint": "deadbeef1234",
        },
        model_path,
    )
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("REQUEST_LOG_PATH", str(log_path))
    monkeypatch.setenv("DRIFT_REPORT_PATH", str(drift_path))
    monkeypatch.setenv("DRIFT_AUTO_ENABLED", "false")
    with TestClient(app) as test_client:
        test_client.model_path = model_path  # type: ignore[attr-defined]
        test_client.log_path = log_path  # type: ignore[attr-defined]
        test_client.drift_path = drift_path  # type: ignore[attr-defined]
        yield test_client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "logreg"
    assert body["labels"] == list(LABELS)


def test_model_info(client):
    resp = client.get("/model")
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_name"] == "logreg"
    assert body["labels"] == list(LABELS)
    assert body["threshold"] == 0.5
    assert body["run_id"] == "logreg_test"
    assert body["data_fingerprint"] == "deadbeef1234"


def test_hot_reload_endpoint(client, trained_pipeline):
    joblib.dump(
        {
            "pipeline": trained_pipeline,
            "model_name": "logreg",
            "labels": list(LABELS),
            "threshold": 0.4,
            "run_id": "logreg_v2",
        },
        client.model_path,
    )
    resp = client.post("/reload")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "reloaded"
    assert body["run_id"] == "logreg_v2"
    assert body["threshold"] == 0.4

    info = client.get("/model").json()
    assert info["run_id"] == "logreg_v2"
    assert info["threshold"] == 0.4


def test_drift_endpoint_without_and_with_report(client):
    resp = client.get("/drift")
    assert resp.status_code == 200
    assert resp.json()["status"] == "no_report"

    client.drift_path.write_text(
        json.dumps({"status": "ok", "drift_detected": True, "n_current": 50}),
        encoding="utf-8",
    )
    resp2 = client.get("/drift")
    assert resp2.status_code == 200
    assert resp2.json()["drift_detected"] is True


def test_corrupt_drift_report_does_not_break_metrics_or_drift(client):
    client.drift_path.write_text("{broken-json", encoding="utf-8")
    assert client.get("/drift").status_code == 200
    assert client.get("/drift").json()["status"] == "no_report"
    assert client.get("/metrics").status_code == 200


@pytest.mark.parametrize(
    "text",
    [
        "WINNER!! Claim your free cash prize now!",
        "URGENT: Verify your bank account at http://secure-bank-check.com or call 09061701461",
        "Are we still meeting for lunch at noon?",
    ],
)
def test_predict_valid_input(client, text):
    resp = client.post("/predict", json={"text": text})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {
        "label",
        "confidence",
        "threat_probability",
        "probabilities",
        "model_name",
        "latency_ms",
    }
    assert body["label"] in set(LABELS)
    assert set(body["probabilities"]) == set(LABELS)
    assert 0.0 <= body["confidence"] <= 1.0
    assert 0.0 <= body["threat_probability"] <= 1.0
    assert body["confidence"] == round(body["confidence"], 4)
    assert body["model_name"] == "logreg"
    assert body["latency_ms"] >= 0.0


def test_predict_logs_anonymous_metadata_only_never_raw_text(client):
    secret_phrase = "SUPER_SECRET_PRIVATE_SMS_TOKEN_98765"
    resp = client.post("/predict", json={"text": f"Hi mom, {secret_phrase}"})
    assert resp.status_code == 200

    raw_log = client.log_path.read_text(encoding="utf-8")
    assert secret_phrase not in raw_log
    entry = json.loads(raw_log.strip().splitlines()[-1])
    assert "text" not in entry
    assert entry["n_chars"] == len(f"Hi mom, {secret_phrase}")
    assert entry["label"] in set(LABELS)


def test_metrics_endpoint_exposes_prometheus_metrics(client):
    client.post("/predict", json={"text": "See you tomorrow morning"})
    resp = client.get("/metrics")
    assert resp.status_code == 200
    text = resp.text
    assert "sms_predictions_total" in text
    assert "sms_request_latency_seconds" in text
    assert "sms_input_chars" in text
    assert "sms_model_info" in text
    assert "sms_drift_detected" in text


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {}, {"text": None}])
def test_predict_invalid_input_returns_422(client, payload):
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_batch_valid_input(client):
    texts = [
        "WINNER!! Claim your free cash prize now!",
        "URGENT verify bank account at http://bad.example",
        "Are we still meeting for lunch at noon?",
    ]
    resp = client.post("/predict/batch", json={"texts": texts})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"predictions", "model_name", "latency_ms"}
    assert body["model_name"] == "logreg"
    assert body["latency_ms"] >= 0.0
    assert len(body["predictions"]) == len(texts)
    for item in body["predictions"]:
        assert set(item) == {"label", "confidence", "threat_probability", "probabilities"}
        assert item["label"] in set(LABELS)
        assert set(item["probabilities"]) == set(LABELS)


@pytest.mark.parametrize(
    "payload",
    [
        {"texts": []},
        {"texts": ["Valid message", "   "]},
        {"texts": [""]},
        {"texts": ["x" * 5001]},
        {"texts": ["ok"] * (MAX_BATCH_SIZE + 1)},
        {},
    ],
)
def test_predict_batch_invalid_input_returns_422(client, payload):
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 422


def test_missing_model_raises_runtime_error(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    with pytest.raises(RuntimeError, match="spam_detection.train"):
        with TestClient(app):
            pass
