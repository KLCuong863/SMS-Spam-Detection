import json

import pandas as pd

from spam_detection.drift import (
    FEATURE_COLUMNS,
    detect_feature_drift,
    detect_label_shift,
    extract_single_text_features,
    extract_text_features,
    run_drift_check,
    save_reference_features,
)


def test_extract_features_anonymous_and_accurate():
    feats = extract_single_text_features("WIN 1000 NOW! Visit http://example.com")
    assert set(feats) == set(FEATURE_COLUMNS)
    assert feats["n_chars"] > 0
    assert feats["n_words"] >= 5
    assert feats["digit_ratio"] > 0.0
    assert feats["upper_ratio"] > 0.0
    assert feats["has_url"] == 1


def test_feature_drift_identical_vs_shifted(small_df):
    ref_feats = extract_text_features(small_df["text"].tolist())
    no_drift = detect_feature_drift(ref_feats, ref_feats, p_value=0.05, share_threshold=0.5)
    assert no_drift["drift_detected"] is False
    assert no_drift["drift_share"] == 0.0

    # Strongly shifted traffic: long uppercase messages packed with digits and URLs
    shifted_texts = [
        f"URGENT FREE OFFER 999999999999 CALL 0909888777 HTTP://SPAM{i}.COM " * 4 for i in range(60)
    ]
    cur_feats = extract_text_features(shifted_texts)
    drifted = detect_feature_drift(ref_feats, cur_feats, p_value=0.05, share_threshold=0.5)
    assert drifted["drift_detected"] is True
    assert drifted["drift_share"] >= 0.5


def test_label_shift_normal_vs_spam_spike(small_df):
    ref_labels = small_df["label"].tolist()
    same = detect_label_shift(ref_labels, ref_labels, p_value=0.05)
    assert same["shift_detected"] is False

    spike_labels = ["spam"] * 80 + ["ham"] * 20
    shifted = detect_label_shift(ref_labels, spike_labels, p_value=0.05)
    assert shifted["shift_detected"] is True
    assert shifted["current_dist"]["spam"] == 0.8


def test_run_drift_check_end_to_end(small_df, tmp_path):
    ref_path = save_reference_features(small_df, tmp_path / "reference_features.csv")
    ref_loaded = pd.read_csv(ref_path)
    assert "text" not in ref_loaded.columns  # privacy: raw SMS text must never be stored

    log_path = tmp_path / "requests.jsonl"
    out_path = tmp_path / "drift_latest.json"

    # Empty logs -> insufficient_data, no crash
    empty_report = run_drift_check(ref_path, log_path, out_path)
    assert empty_report["status"] == "insufficient_data"
    assert empty_report["drift_detected"] is False

    # Write normal anonymous logs matching small_df
    with log_path.open("w", encoding="utf-8", newline="\n") as fh:
        for _, row in small_df.iterrows():
            entry = {**extract_single_text_features(row["text"]), "label": row["label"]}
            fh.write(json.dumps(entry) + "\n")

    ok_report = run_drift_check(ref_path, log_path, out_path)
    assert ok_report["status"] == "ok"
    assert ok_report["n_current"] == len(small_df)
    assert ok_report["drift_detected"] is False
    assert out_path.exists()
