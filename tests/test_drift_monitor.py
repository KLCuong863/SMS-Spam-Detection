import json
import time

import joblib
from fastapi.testclient import TestClient

from spam_detection import LABELS
from spam_detection.api import app
from spam_detection.drift import extract_single_text_features, save_reference_features
from spam_detection.drift_monitor import AutoDriftMonitor, DriftMonitorConfig


def _wait_until(predicate, timeout: float = 3.0, step: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def test_monitor_noop_skip_cooldown_and_force(small_df, tmp_path):
    ref_path = save_reference_features(small_df, tmp_path / "reference_features.csv")
    log_path = tmp_path / "requests.jsonl"
    out_path = tmp_path / "drift_latest.json"
    hist_path = tmp_path / "drift_history.jsonl"

    with log_path.open("w", encoding="utf-8", newline="\n") as fh:
        for _, row in small_df.iterrows():
            entry = {**extract_single_text_features(row["text"]), "label": row["label"]}
            fh.write(json.dumps(entry) + "\n")

    events: list[tuple[str, str]] = []
    cfg = DriftMonitorConfig(
        enabled=True,
        reference_path=ref_path,
        log_path=log_path,
        output_path=out_path,
        history_path=hist_path,
        min_samples=20,
        cooldown_seconds=30.0,
    )
    monitor = AutoDriftMonitor(
        cfg,
        get_model_run_id=lambda: "logreg_unit",
        on_check_event=lambda trig, st: events.append((trig, st)),
    )

    first = monitor.run_once(trigger="interval", force=False)
    assert first is not None
    assert first["status"] == "ok"
    assert first["drift_detected"] is False

    # Same unchanged files -> skipped without recomputing
    second = monitor.run_once(trigger="interval", force=False)
    assert second is None
    assert events[-1] == ("interval", "skipped")

    # Append 1 new entry while within cooldown -> suppressed by cooldown
    with log_path.open("a", encoding="utf-8", newline="\n") as fh:
        entry = {**extract_single_text_features("Quick check"), "label": "ham"}
        fh.write(json.dumps(entry) + "\n")
    third = monitor.run_once(trigger="request_count", force=False)
    assert third is None
    assert events[-1] == ("request_count", "cooldown")

    # force=True bypasses cooldown
    forced = monitor.run_once(trigger="manual", force=True)
    assert forced is not None
    assert forced["trigger"] == "manual"


def test_api_auto_updates_drift_on_traffic_and_exposes_detailed_metrics(
    trained_pipeline, small_df, cfg, tmp_path, monkeypatch
):
    model_path = tmp_path / "model.joblib"
    ref_path = save_reference_features(small_df, tmp_path / "reference_features.csv")
    log_path = tmp_path / "requests.jsonl"
    drift_path = tmp_path / "drift_latest.json"
    hist_path = tmp_path / "drift_history.jsonl"

    joblib.dump(
        {
            "pipeline": trained_pipeline,
            "model_name": "logreg",
            "labels": list(LABELS),
            "threshold": cfg.threshold,
            "run_id": "logreg_v2_auto",
            "data_fingerprint": "cafebabe0001",
        },
        model_path,
    )

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("REFERENCE_FEATURES_PATH", str(ref_path))
    monkeypatch.setenv("REQUEST_LOG_PATH", str(log_path))
    monkeypatch.setenv("DRIFT_REPORT_PATH", str(drift_path))
    monkeypatch.setenv("DRIFT_HISTORY_PATH", str(hist_path))
    monkeypatch.setenv("DRIFT_AUTO_ENABLED", "true")
    monkeypatch.setenv("DRIFT_EVERY_N_REQUESTS", "30")
    monkeypatch.setenv("DRIFT_MIN_SAMPLES", "30")
    monkeypatch.setenv("DRIFT_WINDOW", "120")
    monkeypatch.setenv("DRIFT_COOLDOWN_SECONDS", "0")
    monkeypatch.setenv("DRIFT_INTERVAL_SECONDS", "300")

    secret_token = "PRIVATE_SMS_SECRET_TOKEN_XYZ_999"

    with TestClient(app) as client:
        # 1. Send normal traffic matching small_df -> triggers automatic drift check (no drift)
        normal_batch = small_df["text"].tolist()
        resp = client.post("/predict/batch", json={"texts": normal_batch})
        assert resp.status_code == 200

        assert _wait_until(lambda: drift_path.exists()), "Auto drift report was not created"
        drift_ok = client.get("/drift").json()
        assert drift_ok["status"] == "ok"
        assert drift_ok["trigger"] == "request_count"
        assert drift_ok["model_run_id"] == "logreg_v2_auto"
        assert drift_ok["n_current"] == len(small_df)
        assert drift_ok["feature_drift"]["drift_detected"] is False

        # 2. Send strongly shifted Smishing Surge (window=120 replaces old normal window)
        surge_batch = [
            f"URGENT FREE PRIZE {secret_token} 999999999 CALL 0909888777 HTTP://SCAM{i}.COM " * 3
            for i in range(120)
        ]
        resp_surge = client.post("/predict/batch", json={"texts": surge_batch})
        assert resp_surge.status_code == 200

        assert _wait_until(
            lambda: client.get("/drift").json().get("feature_drift", {}).get("drift_detected")
            is True
        ), "Auto drift did not flip feature_drift to True on Smishing Surge"

        drift_alert = client.get("/drift").json()
        assert drift_alert["drift_detected"] is True
        assert drift_alert["feature_drift"]["drift_detected"] is True

        # 3. Verify detailed Prometheus drift gauges are populated
        metrics_text = client.get("/metrics").text
        for metric_name in (
            "sms_drift_detected 1.0",
            "sms_feature_drift_detected 1.0",
            "sms_label_shift_detected",
            "sms_drift_share",
            "sms_drift_feature_pvalue",
            "sms_drift_feature_ks_stat",
            "sms_label_shift_pvalue",
            "sms_drift_window_samples 120.0",
            "sms_drift_last_check_timestamp_seconds",
            "sms_drift_checks_total",
        ):
            assert metric_name in metrics_text

        # 4. Verify manual POST /drift/check and GET /drift/history
        manual_resp = client.post("/drift/check")
        assert manual_resp.status_code == 200
        assert manual_resp.json()["trigger"] == "manual"

        hist_resp = client.get("/drift/history?limit=10")
        assert hist_resp.status_code == 200
        hist_body = hist_resp.json()
        assert hist_body["count"] >= 3
        assert len(hist_body["entries"]) == hist_body["count"]

        # Invalid limit rejected with 422
        assert client.get("/drift/history?limit=0").status_code == 422
        assert client.get("/drift/history?limit=501").status_code == 422

        # 5. Privacy guarantee: 0% raw SMS text across log, latest report, and history
        assert secret_token not in log_path.read_text(encoding="utf-8")
        assert secret_token not in drift_path.read_text(encoding="utf-8")
        assert secret_token not in hist_path.read_text(encoding="utf-8")
