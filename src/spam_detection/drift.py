"""Lightweight privacy-safe data & label drift detection using SciPy statistics.

Compares anonymous numeric features from recent API requests (`logs/requests.jsonl`)
against reference training features (`reports/reference_features.csv`) using
two-sample Kolmogorov-Smirnov tests and a Chi-square label-shift test.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chisquare, ks_2samp

from spam_detection import LABELS

WORD_RE = re.compile(r"\w+", re.UNICODE)
URL_RE = re.compile(r"(https?://|www\.|\bbit\.ly\b|\bfree\b.*\bhttp)", re.IGNORECASE)

FEATURE_COLUMNS = ("n_chars", "n_words", "digit_ratio", "upper_ratio", "has_url")


def extract_single_text_features(text: str) -> dict[str, float | int]:
    """Extract anonymous numeric metadata from an SMS message (never stores raw text)."""
    raw = str(text)
    n_chars = len(raw)
    words = WORD_RE.findall(raw)
    n_words = len(words)
    denom = max(n_chars, 1)
    digit_ratio = sum(ch.isdigit() for ch in raw) / denom
    upper_ratio = sum(ch.isupper() for ch in raw) / denom
    has_url = int(bool(URL_RE.search(raw)))
    return {
        "n_chars": n_chars,
        "n_words": n_words,
        "digit_ratio": round(digit_ratio, 4),
        "upper_ratio": round(upper_ratio, 4),
        "has_url": has_url,
    }


def extract_text_features(texts: Sequence[str]) -> pd.DataFrame:
    """Vectorized extraction of privacy-safe numeric SMS features."""
    rows = [extract_single_text_features(t) for t in texts]
    return pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))


def save_reference_features(train_df: pd.DataFrame, path: str | Path) -> Path:
    """Persist reference training features + labels (without raw SMS text) for drift checks."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    feats = extract_text_features(train_df["text"].tolist())
    feats["label"] = train_df["label"].reset_index(drop=True)
    feats.to_csv(out, index=False, lineterminator="\n")
    return out


def detect_feature_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    p_value: float = 0.05,
    share_threshold: float = 0.5,
) -> dict[str, Any]:
    """Run two-sample KS tests across numeric features and aggregate drift status."""
    features: dict[str, dict[str, Any]] = {}
    for col in FEATURE_COLUMNS:
        res = ks_2samp(ref_df[col].astype(float), cur_df[col].astype(float))
        features[col] = {
            "statistic": round(float(res.statistic), 4),
            "p_value": round(float(res.pvalue), 6),
            "drifted": bool(res.pvalue < p_value),
            "reference_mean": round(float(ref_df[col].mean()), 4),
            "current_mean": round(float(cur_df[col].mean()), 4),
        }
    drift_share = sum(item["drifted"] for item in features.values()) / len(FEATURE_COLUMNS)
    return {
        "drift_share": round(float(drift_share), 4),
        "drift_detected": bool(drift_share >= share_threshold),
        "p_value_threshold": float(p_value),
        "share_threshold": float(share_threshold),
        "features": features,
    }


def detect_label_shift(
    ref_labels: Sequence[str],
    cur_labels: Sequence[str],
    p_value: float = 0.05,
) -> dict[str, Any]:
    """Check whether predicted ham/spam proportions shifted from training distribution."""
    ref_dist = pd.Series(ref_labels).value_counts(normalize=True).reindex(LABELS, fill_value=0.0)
    cur_counts = pd.Series(cur_labels).value_counts().reindex(LABELS, fill_value=0)
    total = int(cur_counts.sum())
    if total == 0:
        return {
            "reference_dist": ref_dist.round(4).to_dict(),
            "current_dist": {lbl: 0.0 for lbl in LABELS},
            "p_value": None,
            "shift_detected": False,
        }
    expected = np.maximum(ref_dist.values * total, 1e-6)
    expected = expected * (total / expected.sum())
    res = chisquare(cur_counts.values, expected)
    return {
        "reference_dist": ref_dist.round(4).to_dict(),
        "current_dist": (cur_counts / total).round(4).to_dict(),
        "p_value": round(float(res.pvalue), 6),
        "shift_detected": bool(res.pvalue < p_value),
    }


def read_recent_request_logs(path: str | Path, window: int = 500) -> pd.DataFrame:
    """Read up to the most recent ``window`` anonymous JSONL request entries."""
    log_path = Path(path)
    if not log_path.exists():
        return pd.DataFrame(columns=[*FEATURE_COLUMNS, "label"])
    with log_path.open("r", encoding="utf-8") as fh:
        lines = deque((line for line in fh if line.strip()), maxlen=window)
    if not lines:
        return pd.DataFrame(columns=[*FEATURE_COLUMNS, "label"])
    return pd.DataFrame([json.loads(line) for line in lines])


def run_drift_check(
    reference_path: str | Path = "reports/reference_features.csv",
    log_path: str | Path = "logs/requests.jsonl",
    output_path: str | Path = "reports/drift_latest.json",
    window: int = 500,
    p_value: float = 0.05,
    share_threshold: float = 0.5,
) -> dict[str, Any]:
    """Compare recent API request metadata against training reference statistics."""
    ref_path = Path(reference_path)
    if not ref_path.exists():
        raise FileNotFoundError(
            f"Reference features not found at '{ref_path}'. Run `python -m spam_detection.train`."
        )
    ref_df = pd.read_csv(ref_path)
    cur_df = read_recent_request_logs(log_path, window=window)

    if len(cur_df) == 0:
        report: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": "insufficient_data",
            "n_reference": int(len(ref_df)),
            "n_current": 0,
            "drift_detected": False,
        }
    else:
        feat_res = detect_feature_drift(
            ref_df, cur_df, p_value=p_value, share_threshold=share_threshold
        )
        label_res = detect_label_shift(ref_df["label"], cur_df["label"], p_value=p_value)
        report = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": "ok",
            "n_reference": int(len(ref_df)),
            "n_current": int(len(cur_df)),
            "drift_detected": bool(feat_res["drift_detected"] or label_res["shift_detected"]),
            "feature_drift": feat_res,
            "label_shift": label_res,
        }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Run KS/Chi-square drift detection on API logs")
    parser.add_argument("--reference", default="reports/reference_features.csv")
    parser.add_argument("--logs", default="logs/requests.jsonl")
    parser.add_argument("--output", default="reports/drift_latest.json")
    parser.add_argument("--window", type=int, default=500)
    parser.add_argument("--p-value", type=float, default=0.05)
    parser.add_argument("--share-threshold", type=float, default=0.5)
    args = parser.parse_args(argv)

    report = run_drift_check(
        reference_path=args.reference,
        log_path=args.logs,
        output_path=args.output,
        window=args.window,
        p_value=args.p_value,
        share_threshold=args.share_threshold,
    )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
