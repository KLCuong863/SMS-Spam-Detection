import pytest
from fastapi.testclient import TestClient

from spam_detection.api import app, get_artifact
from spam_detection.model import build_pipeline


@pytest.fixture(scope="module")
def client(cfg, splits):
    train_df, _ = splits
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    artifact = {"pipeline": pipe, "model_name": "logreg", "threshold": cfg.threshold}
    app.dependency_overrides[get_artifact] = lambda: artifact
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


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
    assert resp.status_code in (400, 422)
