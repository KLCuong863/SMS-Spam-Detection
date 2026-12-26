"""Lightweight privacy-safe data & label drift detection using SciPy statistics.

Compares anonymous numeric features from recent API requests (`logs/requests.jsonl`)
against reference training features (`reports/reference_features.csv`) using
two-sample Kolmogorov-Smirnov tests and a Chi-square label-shift test.

Supports atomic report persistence, minimum sample guardrails, append-only drift
history (`reports/drift_history.jsonl`), bounded request log trimming, and both
one-shot and continuous ``--watch`` CLI modes.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import tempfile
import time
from collections import deque
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from scipy.stats import chisquare, ks_2samp

from spam_detection import LABELS

logger = logging.getLogger(__name__)

WORD_RE = re.compile(r"\w+", re.UNICODE)
URL_RE = re.compile(r"(https?://|www\.|\bbit\.ly\b|\bfree\b.*\bhttp)", re.IGNORECASE)

FEATURE_COLUMNS = ("n_chars", "n_words", "digit_ratio", "upper_ratio", "has_url")

DEFAULT_REFERENCE_PATH = "reports/reference_features.csv"
DEFAULT_LOG_PATH = "logs/requests.jsonl"
DEFAULT_OUTPUT_PATH = "reports/drift_latest.json"
DEFAULT_HISTORY_PATH = "reports/drift_history.jsonl"
DEFAULT_WINDOW = 500
DEFAULT_MIN_SAMPLES = 30
DEFAULT_P_VALUE = 0.05
DEFAULT_SHARE_THRESHOLD = 0.5


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically so concurrent readers never observe a partial file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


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
    p_value: float = DEFAULT_P_VALUE,
    share_threshold: float = DEFAULT_SHARE_THRESHOLD,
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
    p_value: float = DEFAULT_P_VALUE,
) -> dict[str, Any]:
    """Check whether predicted ham/spam/smishing proportions shifted from training distribution."""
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


def read_recent_request_logs(path: str | Path, window: int = DEFAULT_WINDOW) -> pd.DataFrame:
    """Read up to the most recent ``window`` valid anonymous JSONL request entries."""
    log_path = Path(path)
    if not log_path.exists():
        return pd.DataFrame(columns=[*FEATURE_COLUMNS, "label"])
    with log_path.open("r", encoding="utf-8") as fh:
        lines = deque((line for line in fh if line.strip()), maxlen=window)
    if not lines:
        return pd.DataFrame(columns=[*FEATURE_COLUMNS, "label"])

    records: list[dict[str, Any]] = []
    for line in lines:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(item, dict)
            and all(col in item for col in FEATURE_COLUMNS)
            and "label" in item
        ):
            records.append(item)

    if not records:
        return pd.DataFrame(columns=[*FEATURE_COLUMNS, "label"])
    return pd.DataFrame(records)


def trim_request_log(path: str | Path, max_lines: int = 10000) -> bool:
    """Atomically keep at most the most recent ``max_lines`` entries in ``requests.jsonl``."""
    if max_lines <= 0:
        return False
    log_path = Path(path)
    if not log_path.exists():
        return False

    try:
        total_lines = 0
        tail: deque[str] = deque(maxlen=max_lines)
        with log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    total_lines += 1
                    tail.append(line if line.endswith("\n") else line + "\n")
        if total_lines <= max_lines:
            return False

        fd, tmp_name = tempfile.mkstemp(dir=log_path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
                out.writelines(tail)
            os.replace(tmp_name, log_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return True
    except OSError:
        logger.warning("Could not trim request log %s", log_path, exc_info=True)
        return False


def _summarize_history_entry(report: dict[str, Any]) -> dict[str, Any]:
    """Create a compact, privacy-safe history record from a drift report."""
    feat = report.get("feature_drift") or {}
    label = report.get("label_shift") or {}
    return {
        "timestamp": report.get("timestamp"),
        "status": report.get("status"),
        "trigger": report.get("trigger", "manual"),
        "n_reference": report.get("n_reference", 0),
        "n_current": report.get("n_current", 0),
        "drift_detected": bool(report.get("drift_detected", False)),
        "feature_drift_detected": bool(feat.get("drift_detected", False)),
        "label_shift_detected": bool(label.get("shift_detected", False)),
        "drift_share": feat.get("drift_share"),
        "label_shift_p_value": label.get("p_value"),
        "model_run_id": report.get("model_run_id"),
    }


def append_drift_history(report: dict[str, Any], history_path: str | Path) -> Path:
    """Append a compact drift check summary to an append-only JSONL history file."""
    path = Path(history_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = _summarize_history_entry(report)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry) + "\n")
    return path


def read_drift_history(history_path: str | Path, limit: int = 50) -> list[dict[str, Any]]:
    """Read up to the most recent ``limit`` entries from the drift history JSONL file."""
    path = Path(history_path)
    if not path.exists() or limit <= 0:
        return []
    with path.open("r", encoding="utf-8") as fh:
        lines = deque((line for line in fh if line.strip()), maxlen=limit)
    entries: list[dict[str, Any]] = []
    for line in lines:
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            entries.append(item)
    return entries


def run_drift_check(
    reference_path: str | Path = DEFAULT_REFERENCE_PATH,
    log_path: str | Path = DEFAULT_LOG_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    window: int = DEFAULT_WINDOW,
    p_value: float = DEFAULT_P_VALUE,
    share_threshold: float = DEFAULT_SHARE_THRESHOLD,
    *,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    history_path: str | Path | None = None,
    trigger: str = "manual",
    model_run_id: str | None = None,
    missing_reference_ok: bool = False,
) -> dict[str, Any]:
    """Compare recent API request metadata against training reference statistics."""
    ref_path = Path(reference_path)
    now_iso = datetime.now(UTC).isoformat(timespec="seconds")
    effective_min_samples = max(int(min_samples), 1)
    cur_df = read_recent_request_logs(log_path, window=window)

    if not ref_path.exists():
        if not missing_reference_ok:
            raise FileNotFoundError(
                f"Reference features not found at '{ref_path}'. "
                "Run `python -m spam_detection.train`."
            )
        report: dict[str, Any] = {
            "timestamp": now_iso,
            "status": "no_reference",
            "trigger": trigger,
            "n_reference": 0,
            "n_current": int(len(cur_df)),
            "min_samples": effective_min_samples,
            "drift_detected": False,
            "model_run_id": model_run_id,
        }
        _atomic_write_json(Path(output_path), report)
        if history_path is not None:
            append_drift_history(report, history_path)
        return report

    ref_df = pd.read_csv(ref_path)

    if len(cur_df) < effective_min_samples:
        report = {
            "timestamp": now_iso,
            "status": "insufficient_data",
            "trigger": trigger,
            "n_reference": int(len(ref_df)),
            "n_current": int(len(cur_df)),
            "min_samples": effective_min_samples,
            "drift_detected": False,
            "model_run_id": model_run_id,
        }
    else:
        feat_res = detect_feature_drift(
            ref_df, cur_df, p_value=p_value, share_threshold=share_threshold
        )
        label_res = detect_label_shift(ref_df["label"], cur_df["label"], p_value=p_value)
        report = {
            "timestamp": now_iso,
            "status": "ok",
            "trigger": trigger,
            "n_reference": int(len(ref_df)),
            "n_current": int(len(cur_df)),
            "min_samples": effective_min_samples,
            "drift_detected": bool(feat_res["drift_detected"] or label_res["shift_detected"]),
            "feature_drift": feat_res,
            "label_shift": label_res,
            "model_run_id": model_run_id,
        }

    _atomic_write_json(Path(output_path), report)
    if history_path is not None:
        append_drift_history(report, history_path)
    return report


def _load_drift_defaults() -> dict[str, Any]:
    """Load drift defaults from ``conf/config.yaml`` if available."""
    cfg_path = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"
    defaults: dict[str, Any] = {
        "reference_file": DEFAULT_REFERENCE_PATH,
        "output_file": DEFAULT_OUTPUT_PATH,
        "history_file": DEFAULT_HISTORY_PATH,
        "window": DEFAULT_WINDOW,
        "min_samples": DEFAULT_MIN_SAMPLES,
        "p_value": DEFAULT_P_VALUE,
        "share_threshold": DEFAULT_SHARE_THRESHOLD,
        "interval_seconds": 60,
        "max_log_lines": 10000,
    }
    if not cfg_path.exists():
        return defaults
    try:
        cfg = OmegaConf.load(cfg_path)
        drift_cfg = cfg.get("drift", {})
        if drift_cfg:
            for key in defaults:
                if key in drift_cfg and drift_cfg[key] is not None:
                    defaults[key] = drift_cfg[key]
    except Exception:
        logger.debug("Could not load drift defaults from %s; using built-in defaults", cfg_path)
    return defaults


def _file_sig(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return (-1, -1)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    defaults = _load_drift_defaults()
    parser = argparse.ArgumentParser(description="Run KS/Chi-square drift detection on API logs")
    parser.add_argument("--reference", default=str(defaults["reference_file"]))
    parser.add_argument("--logs", default=DEFAULT_LOG_PATH)
    parser.add_argument("--output", default=str(defaults["output_file"]))
    parser.add_argument("--history", default=str(defaults["history_file"]))
    parser.add_argument("--window", type=int, default=int(defaults["window"]))
    parser.add_argument("--min-samples", type=int, default=int(defaults["min_samples"]))
    parser.add_argument("--p-value", type=float, default=float(defaults["p_value"]))
    parser.add_argument("--share-threshold", type=float, default=float(defaults["share_threshold"]))
    parser.add_argument("--max-log-lines", type=int, default=int(defaults["max_log_lines"]))
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Continuously watch logs and update drift report whenever new requests arrive",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=float(defaults["interval_seconds"]),
        help="Polling interval in seconds when --watch is enabled",
    )
    args = parser.parse_args(argv)

    if not args.watch:
        report = run_drift_check(
            reference_path=args.reference,
            log_path=args.logs,
            output_path=args.output,
            window=args.window,
            p_value=args.p_value,
            share_threshold=args.share_threshold,
            min_samples=args.min_samples,
            history_path=args.history or None,
            trigger="cli",
        )
        print(json.dumps(report, indent=2))
        return report

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ref_path = Path(args.reference)
    log_path = Path(args.logs)
    last_sig: tuple[tuple[int, int], tuple[int, int]] | None = None
    last_report: dict[str, Any] = {}
    logger.info("Starting drift watcher (interval=%.1fs, window=%d)", args.interval, args.window)
    try:
        while True:
            sig = (_file_sig(log_path), _file_sig(ref_path))
            if sig != last_sig:
                trim_request_log(log_path, max_lines=args.max_log_lines)
                last_report = run_drift_check(
                    reference_path=ref_path,
                    log_path=log_path,
                    output_path=args.output,
                    window=args.window,
                    p_value=args.p_value,
                    share_threshold=args.share_threshold,
                    min_samples=args.min_samples,
                    history_path=args.history or None,
                    trigger="watch",
                    missing_reference_ok=True,
                )
                last_sig = (_file_sig(log_path), _file_sig(ref_path))
                logger.info(
                    "Drift check (%s): n_current=%s drift_detected=%s",
                    last_report.get("status"),
                    last_report.get("n_current"),
                    last_report.get("drift_detected"),
                )
            time.sleep(max(args.interval, 1.0))
    except KeyboardInterrupt:
        logger.info("Drift watcher stopped.")
    return last_report


if __name__ == "__main__":
    main()
