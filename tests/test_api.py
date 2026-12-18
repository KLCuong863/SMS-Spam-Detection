import joblib
import pytest
from fastapi.testclient import TestClient

from spam_detection.api import MAX_BATCH_SIZE, app


@pytest.fixture
def client(trained_pipeline, cfg, tmp_path, monkeypatch):
    """Create a temporary model artifact so API tests run without ``models/model.joblib``."""
    model_path = tmp_path / "model.joblib"
    joblib.dump(
        {"pipeline": trained_pipeline, "model_name": "logreg", "threshold": cfg.threshold},
        model_path,
    )
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "logreg"


@pytest.mark.parametrize(
    "text",
    [
        "WINNER!! Claim your free cash prize now, call now!",
        "Are we still meeting for lunch at noon?",
    ],
)
def test_predict_valid_input(client, text):
    resp = client.post("/predict", json={"text": text})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"label", "spam_probability", "model_name", "latency_ms"}
    assert body["label"] in {"ham", "spam"}
    assert 0.0 <= body["spam_probability"] <= 1.0
    assert body["spam_probability"] == round(body["spam_probability"], 4)
    assert body["model_name"] == "logreg"
    assert body["latency_ms"] >= 0.0


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {}, {"text": None}])
def test_predict_invalid_input_returns_422(client, payload):
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_batch_valid_input(client):
    texts = [
        "WINNER!! Claim your free cash prize now, call now!",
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
        assert set(item) == {"label", "spam_probability"}
        assert item["label"] in {"ham", "spam"}
        assert 0.0 <= item["spam_probability"] <= 1.0
        assert item["spam_probability"] == round(item["spam_probability"], 4)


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
