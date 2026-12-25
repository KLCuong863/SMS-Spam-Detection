"""3-class training entry point (Hydra): ingest -> preprocess -> train -> val -> test -> promote.

Usage (from repository root)::

    python -m spam_detection.train
    python -m spam_detection.train models.logreg.C=1.0 features.max_features=4000
"""

from __future__ import annotations

import csv
import json
import logging
import os
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import hydra
import joblib
import numpy as np
from omegaconf import DictConfig, OmegaConf

from spam_detection import LABELS
from spam_detection.drift import save_reference_features
from spam_detection.evaluate import (
    compute_learning_curve,
    evaluate,
    predict_proba_matrix,
    predict_with_threshold,
    save_confusion_matrix,
    save_evaluation_report,
    select_best_threshold,
    threshold_sweep,
)
from spam_detection.model import build_pipeline
from spam_detection.preprocess import run_preprocess
from spam_detection.promote import evaluate_and_promote

logger = logging.getLogger(__name__)


def _abs(path: str) -> Path:
    return Path(hydra.utils.to_absolute_path(path))


def _notify_api_reload(reload_api_url: str, timeout: float = 5.0) -> dict[str, Any]:
    """Notify a running FastAPI service to hot-reload the promoted model artifact."""
    endpoint = f"{reload_api_url.rstrip('/')}/reload"
    req = urllib.request.Request(endpoint, data=b"", method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
            logger.info("Triggered API hot-reload at %s -> %s", endpoint, body.get("status"))
            return {"triggered": True, "endpoint": endpoint, "ok": True, "response": body}
    except Exception as exc:
        logger.warning("API hot-reload at %s failed (non-fatal): %s", endpoint, exc)
        return {"triggered": True, "endpoint": endpoint, "ok": False, "error": str(exc)}


def _init_wandb(cfg: DictConfig):
    """Initialize Weights & Biases if enabled; warn and continue on failure."""
    if not cfg.wandb.enabled:
        return None
    if not os.environ.get("WANDB_API_KEY"):
        logger.warning("wandb.enabled=true but WANDB_API_KEY is not set; skipping W&B logging.")
        return None
    try:
        import wandb
    except ImportError:
        logger.warning("wandb is not installed; skipping W&B logging.")
        return None
    return wandb.init(
        project=cfg.wandb.get("project", "sms-spam-detection"),
        config=OmegaConf.to_container(cfg, resolve=True),
    )


def _append_history(path: Path, row: dict) -> None:
    fieldnames = list(row.keys())
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            if set(fieldnames) <= set(existing_fields):
                with path.open("a", newline="", encoding="utf-8") as out:
                    writer = csv.DictWriter(out, fieldnames=existing_fields, lineterminator="\n")
                    writer.writerow(row)
                return
            existing_rows = list(reader)

        merged_fields = existing_fields + [k for k in fieldnames if k not in existing_fields]
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=merged_fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(existing_rows)
            writer.writerow(row)
        return

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)


def run(cfg: DictConfig) -> dict:
    base_dir = Path(hydra.utils.get_original_cwd())
    train_df, val_df, test_df, prep_report = run_preprocess(cfg, base_dir=base_dir)
    logger.info(
        "Split ready: train=%d, val=%d, test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    reports_dir = _abs(cfg.paths.reports_dir)
    models_dir = _abs(cfg.paths.models_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    wandb_run = _init_wandb(cfg)
    now_utc = datetime.now(UTC)
    timestamp = now_utc.isoformat(timespec="seconds")

    # Save privacy-safe reference features from training split for drift detection
    save_reference_features(train_df, reports_dir / "reference_features.csv")

    pipelines = {}
    val_probas_by_model: dict[str, np.ndarray] = {}
    test_probas_by_model: dict[str, np.ndarray] = {}

    for name in cfg.models:
        pipeline = build_pipeline(name, cfg)
        pipeline.fit(train_df["text"], train_df["label"])
        pipelines[name] = pipeline
        val_probas_by_model[name] = predict_proba_matrix(pipeline, val_df["text"].tolist())
        test_probas_by_model[name] = predict_proba_matrix(pipeline, test_df["text"].tolist())

    serve = cfg.train.serve_model
    if serve not in pipelines:
        raise ValueError(f"serve_model '{serve}' is not in configured models {list(pipelines)}")

    # Threshold selection strictly on validation set (never peeks at test set)
    sweep_thresholds = list(cfg.train.get("threshold_sweep", [0.3, 0.4, 0.5, 0.6]))
    if bool(cfg.train.get("auto_select_threshold", True)):
        selected_threshold, sweep_rows = select_best_threshold(
            val_df["label"],
            val_probas_by_model[serve],
            thresholds=sweep_thresholds,
            min_ham_specificity=float(cfg.train.get("min_ham_specificity", 0.98)),
            fallback=float(cfg.threshold),
        )
    else:
        selected_threshold = float(cfg.threshold)
        sweep_rows = threshold_sweep(
            val_df["label"], val_probas_by_model[serve], thresholds=sweep_thresholds
        )
    logger.info("Selected threat threshold on val (%s): %.2f", serve, selected_threshold)

    results: dict[str, dict] = {}
    val_results: dict[str, dict] = {}
    for name in cfg.models:
        y_val_pred = predict_with_threshold(val_probas_by_model[name], threshold=selected_threshold)
        val_metrics = evaluate(val_df["label"], y_val_pred, val_probas_by_model[name])
        val_results[name] = {
            "macro_f1": val_metrics["macro_f1"],
            "ham_specificity": val_metrics["ham_specificity"],
            "pr_auc_macro": val_metrics["pr_auc_macro"],
            "accuracy": val_metrics["accuracy"],
        }

        y_test_pred = predict_with_threshold(
            test_probas_by_model[name], threshold=selected_threshold
        )
        metrics = evaluate(test_df["label"], y_test_pred, test_probas_by_model[name])
        save_confusion_matrix(
            metrics["confusion_matrix"],
            reports_dir / f"confusion_matrix_{name}.csv",
        )
        results[name] = {
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "ham_specificity": metrics["ham_specificity"],
            "roc_auc_ovr": metrics["roc_auc_ovr"],
            "pr_auc_macro": metrics["pr_auc_macro"],
            "log_loss": metrics["log_loss"],
            "accuracy": metrics["accuracy"],
            "per_class": metrics["per_class"],
            "threshold": selected_threshold,
            "n_test": int(len(test_df)),
            "confusion_matrix": metrics["confusion_matrix"],
        }
        logger.info(
            "%s (test): macro_f1=%.4f ham_spec=%.4f",
            name,
            metrics["macro_f1"],
            metrics["ham_specificity"],
        )

        _append_history(
            reports_dir / "metrics_history.csv",
            {
                "timestamp": timestamp,
                "model": name,
                "seed": cfg.seed,
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
                "ham_specificity": metrics["ham_specificity"],
                "spam_f1": metrics["per_class"]["spam"]["f1"],
                "smishing_f1": metrics["per_class"]["smishing"]["f1"],
                "roc_auc_ovr": metrics["roc_auc_ovr"],
                "pr_auc_macro": metrics["pr_auc_macro"],
                "log_loss": metrics["log_loss"],
                "accuracy": metrics["accuracy"],
                "threshold": selected_threshold,
                "n_test": int(len(test_df)),
            },
        )
        if wandb_run is not None:
            wandb_payload = {
                f"{name}/macro_f1": metrics["macro_f1"],
                f"{name}/weighted_f1": metrics["weighted_f1"],
                f"{name}/ham_specificity": metrics["ham_specificity"],
                f"{name}/spam_f1": metrics["per_class"]["spam"]["f1"],
                f"{name}/smishing_f1": metrics["per_class"]["smishing"]["f1"],
                f"{name}/accuracy": metrics["accuracy"],
            }
            for key in ("roc_auc_ovr", "pr_auc_macro", "log_loss"):
                if metrics[key] is not None:
                    wandb_payload[f"{name}/{key}"] = metrics[key]
            wandb_run.log(wandb_payload)

    lc_fractions = list(cfg.train.get("learning_curve_fractions", [0.25, 0.5, 0.75, 1.0]))
    lc_rows = compute_learning_curve(
        lambda: build_pipeline(serve, cfg),
        train_df,
        test_df,
        threshold=selected_threshold,
        fractions=lc_fractions,
        seed=int(cfg.seed),
    )

    run_id = f"{serve}_{now_utc.strftime('%Y%m%d-%H%M%S')}"
    candidates_dir = models_dir / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = candidates_dir / f"{run_id}.joblib"
    joblib.dump(
        {
            "pipeline": pipelines[serve],
            "model_name": serve,
            "labels": list(LABELS),
            "threshold": selected_threshold,
            "run_id": run_id,
            "data_fingerprint": prep_report["data_manifest"]["fingerprint_sha256"],
        },
        candidate_path,
    )
    (candidates_dir / f"{run_id}.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "timestamp": timestamp,
                "model_name": serve,
                "labels": list(LABELS),
                "threshold": selected_threshold,
                "metrics": results[serve],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    promote_cfg = cfg.get("promote", {})
    min_ham_spec = promote_cfg.get("min_ham_specificity")
    promotion = evaluate_and_promote(
        models_dir=models_dir,
        reports_dir=reports_dir,
        run_id=run_id,
        model_name=serve,
        candidate_path=candidate_path,
        candidate_metrics=results[serve],
        metric_name=str(promote_cfg.get("metric", "macro_f1")),
        min_delta=float(promote_cfg.get("min_delta", 0.0)),
        min_ham_specificity=float(min_ham_spec) if min_ham_spec is not None else None,
        serve_file=cfg.paths.model_file,
        force=bool(promote_cfg.get("force", False)),
    )
    logger.info(
        "Promotion gate (%s): promoted=%s (%s)",
        run_id,
        promotion["promoted"],
        promotion["reason"],
    )

    reload_url = cfg.train.get("reload_api_url") or os.environ.get("RELOAD_API_URL")
    reload_info: dict[str, Any] | None = None
    if promotion["promoted"] and reload_url:
        reload_info = _notify_api_reload(str(reload_url))

    summary = {
        "timestamp": timestamp,
        "run_id": run_id,
        "seed": cfg.seed,
        "labels": list(LABELS),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "serve_model": serve,
        "selected_threshold": selected_threshold,
        "data_manifest": prep_report["data_manifest"],
        "cleaning": prep_report["cleaning"],
        "config": OmegaConf.to_container(cfg, resolve=True),
        "val_results": val_results,
        "results": results,
        "threshold_sweep": sweep_rows,
        "learning_curve": lc_rows,
        "promotion": promotion,
        "reload": reload_info,
    }
    (reports_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    report_path = save_evaluation_report(summary, reports_dir / "evaluation_report.md")
    logger.info("Saved evaluation report to %s", report_path)

    if wandb_run is not None:
        wandb_run.finish()
    return results


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
