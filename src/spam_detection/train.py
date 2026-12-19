"""Training entry point (Hydra).

Usage (from repository root)::

    python -m spam_detection.train
    python -m spam_detection.train models.logreg.C=1.0 features.max_features=3000
"""

from __future__ import annotations

import csv
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path

import hydra
import joblib
import numpy as np
from omegaconf import DictConfig, OmegaConf

from spam_detection import LABELS, POSITIVE_LABEL
from spam_detection.data import download, load_data, split
from spam_detection.drift import save_reference_features
from spam_detection.evaluate import (
    compute_learning_curve,
    evaluate,
    save_confusion_matrix,
    save_evaluation_report,
    spam_proba,
    threshold_sweep,
)
from spam_detection.model import build_pipeline
from spam_detection.promote import evaluate_and_promote

logger = logging.getLogger(__name__)


def _abs(path: str) -> Path:
    return Path(hydra.utils.to_absolute_path(path))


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
    data_path = download(
        raw_dir=_abs(cfg.data.raw_dir),
        url=cfg.data.url,
        file_name=cfg.data.file_name,
    )
    df = load_data(data_path)
    train_df, test_df = split(df, test_size=cfg.test_size, seed=cfg.seed)
    logger.info("Train: %d rows, test: %d rows", len(train_df), len(test_df))

    reports_dir = _abs(cfg.paths.reports_dir)
    models_dir = _abs(cfg.paths.models_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    wandb_run = _init_wandb(cfg)
    now_utc = datetime.now(UTC)
    timestamp = now_utc.isoformat(timespec="seconds")
    threshold = float(cfg.threshold)
    results: dict[str, dict] = {}
    pipelines = {}
    probas_by_model: dict[str, np.ndarray] = {}

    save_reference_features(train_df, reports_dir / "reference_features.csv")

    for name in cfg.models:
        pipeline = build_pipeline(name, cfg)
        pipeline.fit(train_df["text"], train_df["label"])

        y_proba = spam_proba(pipeline, test_df["text"].tolist())
        probas_by_model[name] = y_proba
        y_pred = np.where(y_proba >= threshold, POSITIVE_LABEL, LABELS[0])
        metrics = evaluate(test_df["label"], y_pred, y_proba)

        save_confusion_matrix(
            metrics["confusion_matrix"],
            reports_dir / f"confusion_matrix_{name}.csv",
        )
        results[name] = {
            "precision_spam": metrics["precision"],
            "recall_spam": metrics["recall"],
            "f1_spam": metrics["f1"],
            "specificity": metrics["specificity"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "log_loss": metrics["log_loss"],
            "accuracy": metrics["accuracy"],
            "threshold": threshold,
            "n_test": int(len(test_df)),
            "confusion_matrix": metrics["confusion_matrix"],
        }
        pipelines[name] = pipeline
        logger.info("%s: %s", name, json.dumps(results[name]))

        _append_history(
            reports_dir / "metrics_history.csv",
            {
                "timestamp": timestamp,
                "model": name,
                "seed": cfg.seed,
                "precision_spam": metrics["precision"],
                "recall_spam": metrics["recall"],
                "f1_spam": metrics["f1"],
                "specificity": metrics["specificity"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "log_loss": metrics["log_loss"],
                "accuracy": metrics["accuracy"],
                "threshold": threshold,
                "n_test": int(len(test_df)),
            },
        )
        if wandb_run is not None:
            wandb_payload = {
                f"{name}/precision_spam": metrics["precision"],
                f"{name}/recall_spam": metrics["recall"],
                f"{name}/f1_spam": metrics["f1"],
                f"{name}/specificity": metrics["specificity"],
                f"{name}/accuracy": metrics["accuracy"],
            }
            for key in ("roc_auc", "pr_auc", "log_loss"):
                if metrics[key] is not None:
                    wandb_payload[f"{name}/{key}"] = metrics[key]
            wandb_run.log(wandb_payload)

    serve = cfg.train.serve_model
    if serve not in pipelines:
        raise ValueError(f"serve_model '{serve}' is not in configured models {list(pipelines)}")

    sweep_thresholds = list(cfg.train.get("threshold_sweep", [0.3, 0.4, 0.5, 0.6]))
    sweep_rows = threshold_sweep(test_df["label"], probas_by_model[serve], sweep_thresholds)

    lc_fractions = list(cfg.train.get("learning_curve_fractions", [0.25, 0.5, 0.75, 1.0]))
    lc_rows = compute_learning_curve(
        lambda: build_pipeline(serve, cfg),
        train_df,
        test_df,
        threshold=threshold,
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
            "threshold": threshold,
            "run_id": run_id,
        },
        candidate_path,
    )
    (candidates_dir / f"{run_id}.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "timestamp": timestamp,
                "model_name": serve,
                "threshold": threshold,
                "metrics": results[serve],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    promote_cfg = cfg.get("promote", {})
    promotion = evaluate_and_promote(
        models_dir=models_dir,
        reports_dir=reports_dir,
        run_id=run_id,
        model_name=serve,
        candidate_path=candidate_path,
        candidate_metrics=results[serve],
        metric_name=str(promote_cfg.get("metric", "f1_spam")),
        min_delta=float(promote_cfg.get("min_delta", 0.0)),
        serve_file=cfg.paths.model_file,
        force=bool(promote_cfg.get("force", False)),
    )
    logger.info(
        "Promotion gate (%s): promoted=%s (%s)",
        run_id,
        promotion["promoted"],
        promotion["reason"],
    )

    summary = {
        "timestamp": timestamp,
        "run_id": run_id,
        "seed": cfg.seed,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "serve_model": serve,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "results": results,
        "threshold_sweep": sweep_rows,
        "learning_curve": lc_rows,
        "promotion": promotion,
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
