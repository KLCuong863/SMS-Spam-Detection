import joblib
import pytest
from fastapi.testclient import TestClient

from spam_detection.api import app
from spam_detection.model import build_pipeline


@pytest.fixture
def client(cfg, splits, tmp_path, monkeypatch):
    train_df, _ = splits
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    model_path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": pipe, "model_name": "logreg", "threshold": cfg.threshold}, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "model_name": "logreg"}


@pytest.mark.parametrize(
    "text",
    ["WINNER!! You have won a free prize. Call now to claim!", "Are we still meeting for lunch?"],
)
def test_predict_schema(client, text):
    resp = client.post("/predict", json={"text": text})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"label", "spam_probability", "model_name"}
    assert body["label"] in {"ham", "spam"}
    assert 0.0 <= body["spam_probability"] <= 1.0
    assert body["spam_probability"] == round(body["spam_probability"], 4)
    assert body["model_name"] == "logreg"


def test_predict_obvious_spam(client):
    resp = client.post(
        "/predict",
        json={"text": "URGENT! You have won a 1 week FREE membership. Txt WIN to 80086 now"},
    )
    assert resp.json()["label"] == "spam"


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "   "}, {}, {"text": None}])
def test_predict_invalid_input(client, payload):
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_missing_model_raises_runtime_error(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nonexistent.joblib"))
    with pytest.raises(RuntimeError, match="spam_detection.train"):
        with TestClient(app):
            pass
