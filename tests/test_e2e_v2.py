"""Comprehensive A-to-Z integration, contract, config, demo, and offline verification tests."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import joblib
import pandas as pd
import yaml
from fastapi.testclient import TestClient

from spam_detection import LABELS
from spam_detection.api import app
from spam_detection.data import split_train_val_test
from spam_detection.drift import save_reference_features
from spam_detection.evaluate import (
    evaluate,
    predict_proba_matrix,
    predict_with_threshold,
    select_best_threshold,
)
from spam_detection.model import build_pipeline
from spam_detection.model_transfer import export_model_bundle, install_model_bundle
from spam_detection.preprocess import clean_dataset
from spam_detection.promote import evaluate_and_promote

REPO_ROOT = Path(__file__).resolve().parents[1]


def _wait_until(predicate, timeout: float = 3.0, step: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def test_full_a_to_z_pipeline_online_auto_drift_and_offline_transfer(
    small_df, cfg, tmp_path, monkeypatch
):
    """End-to-end A->Z: clean, split, train, promote, bundle, online v2 & offline serve."""
    # 1. Multi-source cleaning (add duplicate + refinement + empty noise)
    noisy_df = small_df.copy()
    noisy_df["source"] = "mendeley"
    extra = pd.DataFrame(
        [
            {"label": "spam", "text": small_df.iloc[-1]["text"], "source": "uci"},
            {"label": "ham", "text": "   ", "source": "uci"},
            {"label": "invalid_lbl", "text": "hello world", "source": "uci"},
        ]
    )
    cleaned_df, clean_report = clean_dataset(pd.concat([noisy_df, extra], ignore_index=True))
    assert clean_report["n_invalid_labels_dropped"] == 1
    assert clean_report["n_short_or_empty_dropped"] == 1
    assert len(cleaned_df) > 0

    # 2. Stratified 3-way split with zero text leakage across splits
    train_df, val_df, test_df = split_train_val_test(
        cleaned_df, val_size=0.15, test_size=0.15, seed=42
    )
    train_texts = set(train_df["text"].str.lower())
    val_texts = set(val_df["text"].str.lower())
    test_texts = set(test_df["text"].str.lower())
    assert len(train_texts & val_texts) == 0
    assert len(train_texts & test_texts) == 0
    assert len(val_texts & test_texts) == 0

    # 3. Train champion pipeline, choose threshold on val, evaluate on test
    pipe = build_pipeline("logreg", cfg)
    pipe.fit(train_df["text"], train_df["label"])
    val_proba = predict_proba_matrix(pipe, val_df["text"].tolist())
    best_th, _ = select_best_threshold(
        val_df["label"], val_proba, thresholds=[0.3, 0.4, 0.5, 0.6], min_ham_specificity=0.8
    )
    test_proba = predict_proba_matrix(pipe, test_df["text"].tolist())
    test_pred = predict_with_threshold(test_proba, threshold=best_th)
    metrics = evaluate(test_df["label"], test_pred, test_proba)
    assert metrics["macro_f1"] > 0.5

    # 4. Atomic registry + Promotion Gate
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    cand_path = models_dir / "candidates" / "logreg_e2e_v2.joblib"
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipe,
            "model_name": "logreg",
            "labels": list(LABELS),
            "threshold": best_th,
            "run_id": "logreg_e2e_v2",
            "data_fingerprint": "e2e_sha_0001",
        },
        cand_path,
    )
    promo = evaluate_and_promote(
        models_dir=models_dir,
        reports_dir=reports_dir,
        run_id="logreg_e2e_v2",
        model_name="logreg",
        candidate_path=cand_path,
        candidate_metrics=metrics,
        metric_name="macro_f1",
        min_delta=0.0,
        min_ham_specificity=0.8,
    )
    assert promo["promoted"] is True
    prod_model = models_dir / "model.joblib"
    assert prod_model.is_file()

    # 5. Online v2 Serving + AutoDriftMonitor (0% raw SMS privacy)
    ref_path = save_reference_features(train_df, reports_dir / "reference_features.csv")
    online_log = tmp_path / "logs" / "requests_v2.jsonl"
    online_drift = reports_dir / "drift_latest_v2.json"
    online_hist = reports_dir / "drift_history_v2.jsonl"

    monkeypatch.setenv("MODEL_PATH", str(prod_model))
    monkeypatch.setenv("REFERENCE_FEATURES_PATH", str(ref_path))
    monkeypatch.setenv("REQUEST_LOG_PATH", str(online_log))
    monkeypatch.setenv("DRIFT_REPORT_PATH", str(online_drift))
    monkeypatch.setenv("DRIFT_HISTORY_PATH", str(online_hist))
    monkeypatch.setenv("DRIFT_AUTO_ENABLED", "true")
    monkeypatch.setenv("DRIFT_EVERY_N_REQUESTS", "30")
    monkeypatch.setenv("DRIFT_MIN_SAMPLES", "30")
    monkeypatch.setenv("DRIFT_WINDOW", "80")
    monkeypatch.setenv("DRIFT_COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("DRIFT_INTERVAL_SECONDS", "300")

    secret = "TOP_SECRET_E2E_TOKEN_4455"
    with TestClient(app) as online_client:
        assert online_client.get("/health").status_code == 200
        assert online_client.get("/model").json()["run_id"] == "logreg_e2e_v2"

        surge = [
            f"URGENT BONUS {secret} 999999999 CALL 0909888777 HTTP://SCAM{i}.COM " * 3
            for i in range(40)
        ]
        assert online_client.post("/predict/batch", json={"texts": surge}).status_code == 200
        assert _wait_until(lambda: online_drift.exists()), "Online auto-drift failed to trigger"
        assert online_client.get("/drift").json()["drift_detected"] is True
        assert online_client.get("/drift/history").json()["count"] >= 1
        assert "sms_feature_drift_detected 1.0" in online_client.get("/metrics").text
        assert secret not in online_log.read_text(encoding="utf-8")
        assert secret not in online_drift.read_text(encoding="utf-8")
        assert secret not in online_hist.read_text(encoding="utf-8")

    # 6. Offline Model Transfer -> Prediction-Only Offline Serving (no drift, no log)
    bundle = export_model_bundle(prod_model, tmp_path / "transfer" / "sms-model.zip")
    prod_sha = hashlib.sha256(prod_model.read_bytes()).hexdigest()
    offline_model = tmp_path / "machine_b" / "models" / "model.joblib"
    install_model_bundle(bundle, offline_model, expected_sha256=prod_sha)

    offline_drift = tmp_path / "machine_b" / "reports" / "drift_latest.json"
    monkeypatch.setenv("MODEL_PATH", str(offline_model))
    monkeypatch.setenv("REQUEST_LOG_PATH", "")
    monkeypatch.setenv("DRIFT_AUTO_ENABLED", "false")
    monkeypatch.setenv("DRIFT_REPORT_PATH", str(offline_drift))

    with TestClient(app) as offline_client:
        assert offline_client.get("/health").status_code == 200
        pred_resp = offline_client.post(
            "/predict", json={"text": "URGENT! Verify bank at http://bad.example now"}
        )
        assert pred_resp.status_code == 200
        assert pred_resp.json()["label"] in set(LABELS)
        assert offline_client.post("/reload").status_code == 200
        assert offline_client.get("/drift").json()["status"] == "no_report"
        assert not offline_drift.exists()


def test_docker_compose_v2_and_offline_isolation_contracts():
    v2_compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert v2_compose["name"] == "sms-spam-v2"
    assert set(v2_compose["services"]) == {"api_v2", "prometheus_v2", "grafana_v2"}
    assert v2_compose["services"]["api_v2"]["image"] == "sms-spam-api:v2"
    assert v2_compose["services"]["api_v2"]["container_name"] == "sms-spam-v2-api"
    assert "8001" in v2_compose["services"]["api_v2"]["ports"][0]
    assert "19091" in v2_compose["services"]["prometheus_v2"]["ports"][0]
    assert "3001" in v2_compose["services"]["grafana_v2"]["ports"][0]
    assert v2_compose["services"]["api_v2"]["environment"]["DRIFT_AUTO_ENABLED"]

    offline_compose = yaml.safe_load(
        (REPO_ROOT / "docker-compose.offline.yml").read_text(encoding="utf-8")
    )
    assert offline_compose["name"] == "sms-spam-offline"
    api_env = offline_compose["services"]["api"]["environment"]
    assert api_env["DRIFT_AUTO_ENABLED"] == "false"
    assert api_env["REQUEST_LOG_PATH"] == ""
    assert "19090" in offline_compose["services"]["prometheus"]["ports"][0]
    graf_env = offline_compose["services"]["grafana"]["environment"]
    assert graf_env["GF_PLUGINS_PREINSTALL_DISABLED"] == "true"
    assert graf_env["GF_ANALYTICS_CHECK_FOR_UPDATES"] == "false"


def test_monitoring_v1_untouched_and_monitoring_v2_consistent():
    v1_dash = json.loads(
        (REPO_ROOT / "monitoring/grafana/dashboards/sms_spam.json").read_text(encoding="utf-8")
    )
    assert v1_dash["uid"] == "sms-spam-mlops"
    assert len(v1_dash["panels"]) == 5

    v2_dash = json.loads(
        (REPO_ROOT / "monitoring_v2/grafana/dashboards/sms_spam_v2.json").read_text(
            encoding="utf-8"
        )
    )
    assert v2_dash["uid"] == "sms-spam-mlops-v2"
    assert len(v2_dash["panels"]) == 11

    v2_prom = yaml.safe_load(
        (REPO_ROOT / "monitoring_v2/prometheus.yml").read_text(encoding="utf-8")
    )
    assert v2_prom["scrape_configs"][0]["static_configs"][0]["targets"] == ["api_v2:8000"]

    v2_ds = yaml.safe_load(
        (REPO_ROOT / "monitoring_v2/grafana/provisioning/datasources/prometheus.yml").read_text(
            encoding="utf-8"
        )
    )
    v2_alerts = yaml.safe_load(
        (REPO_ROOT / "monitoring_v2/grafana/provisioning/alerting/alerts.yml").read_text(
            encoding="utf-8"
        )
    )
    ds_uid = v2_ds["datasources"][0]["uid"]
    alert_ds_uid = v2_alerts["groups"][0]["rules"][0]["data"][0]["datasourceUid"]
    assert ds_uid == "prometheus_v2"
    assert alert_ds_uid == ds_uid


def test_demo_dataset_and_payloads_work_with_api(trained_pipeline, cfg, tmp_path, monkeypatch):
    demo_csv = REPO_ROOT / "demo" / "demo_test.csv"
    demo_json = REPO_ROOT / "demo" / "demo_api_payloads.json"
    assert demo_csv.is_file()
    assert demo_json.is_file()

    df = pd.read_csv(demo_csv)
    assert len(df) == 30
    assert set(df.columns) >= {"label", "text"}
    assert set(df["label"].str.strip().str.lower()).issubset(set(LABELS))
    assert (df["text"].astype(str).str.strip().str.len() > 0).all()

    payloads = json.loads(demo_json.read_text(encoding="utf-8"))
    model_path = tmp_path / "demo_model.joblib"
    joblib.dump(
        {
            "pipeline": trained_pipeline,
            "model_name": "logreg",
            "labels": list(LABELS),
            "threshold": cfg.threshold,
            "run_id": "demo_check",
        },
        model_path,
    )
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("REQUEST_LOG_PATH", "")
    monkeypatch.setenv("DRIFT_AUTO_ENABLED", "false")

    with TestClient(app) as client:
        for sample in payloads.get("single_predict", []):
            resp = client.post("/predict", json={"text": sample["text"]})
            assert resp.status_code == 200
            assert resp.json()["label"] in set(LABELS)
        batch_payload = payloads.get("batch_predict")
        if isinstance(batch_payload, dict) and "texts" in batch_payload:
            resp = client.post("/predict/batch", json={"texts": batch_payload["texts"]})
            assert resp.status_code == 200
            assert len(resp.json()["predictions"]) == len(batch_payload["texts"])


def test_offline_shell_scripts_use_lf_and_bash_shebang():
    expected_scripts = {
        "start_lan_registry.sh",
        "export_offline_deployment.sh",
        "serve_lan_deployment.sh",
        "install_offline_deployment.sh",
    }
    scripts_dir = REPO_ROOT / "scripts"
    found = {p.name for p in scripts_dir.glob("*.sh")}
    assert expected_scripts.issubset(found)
    for name in expected_scripts:
        raw = (scripts_dir / name).read_bytes()
        assert b"\r\n" not in raw, f"{name} must use LF line endings for WSL2/Linux compatibility"
        assert raw.startswith(b"#!/usr/bin/env bash\n"), f"{name} missing bash shebang"
