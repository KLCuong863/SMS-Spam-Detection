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
from omegaconf import DictConfig, OmegaConf

from spam_detection.data import download_data, load_data, split_data
from spam_detection.evaluate import evaluate, save_confusion_matrix
from spam_detection.model import build_pipeline

logger = logging.getLogger(__name__)

# Config dir is resolved from the current working directory (run from repo root),
# so it also works when the package is installed (e.g. inside Docker).
CONFIG_DIR = os.environ.get("SPAM_CONFIG_DIR", str(Path.cwd() / "conf"))


def _abs(path: str) -> Path:
    return Path(hydra.utils.to_absolute_path(path))


def _init_wandb(cfg: DictConfig):
    """Return a wandb run if enabled and available, otherwise ``None``."""
    if not cfg.wandb.enabled or not os.environ.get("WANDB_API_KEY"):
        return None
    try:
        import wandb
    except ImportError:
        logger.warning("wandb is not installed, falling back to file logging.")
        return None
    return wandb.init(project=cfg.wandb.project, config=OmegaConf.to_container(cfg, resolve=True))


def _append_history(path: Path, row: dict) -> None:
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run(cfg: DictConfig) -> dict:
    data_path = download_data(cfg.data.url, _abs(cfg.data.raw_dir), cfg.data.file_name)
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split_data(df, cfg.data.test_size, cfg.seed)
    logger.info("Train: %d rows, test: %d rows", len(X_train), len(X_test))

    reports_dir = _abs(cfg.paths.reports_dir)
    models_dir = _abs(cfg.paths.models_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    wandb_run = _init_wandb(cfg)
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    threshold = float(cfg.train.threshold)
    results: dict[str, dict] = {}
    pipelines = {}

    for name in cfg.train.models_to_train:
        pipeline = build_pipeline(
            name,
            OmegaConf.to_container(cfg.features, resolve=True),
            OmegaConf.to_container(cfg.models[name], resolve=True),
            cfg.seed,
        )
        pipeline.fit(X_train, y_train)  # TF-IDF fit on train only
        metrics, cm_df = evaluate(pipeline, X_test, y_test, threshold)
        save_confusion_matrix(cm_df, reports_dir / f"confusion_matrix_{name}.csv")
        results[name] = metrics
        pipelines[name] = pipeline
        logger.info("%s: %s", name, json.dumps(metrics))
        logger.info("Confusion matrix (%s):\n%s", name, cm_df.to_string())

        _append_history(
            reports_dir / "metrics_history.csv",
            {"timestamp": timestamp, "model": name, "seed": cfg.seed, **metrics},
        )
        if wandb_run is not None:
            wandb_run.log({f"{name}/{k}": v for k, v in metrics.items()})

    summary = {
        "timestamp": timestamp,
        "seed": cfg.seed,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "serve_model": cfg.train.serve_model,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "results": results,
    }
    (reports_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    serve = cfg.train.serve_model
    if serve not in pipelines:
        raise ValueError(f"serve_model '{serve}' is not in models_to_train")
    model_path = models_dir / cfg.paths.model_file
    joblib.dump(
        {"pipeline": pipelines[serve], "model_name": serve, "threshold": threshold}, model_path
    )
    logger.info("Saved %s model to %s", serve, model_path)

    if wandb_run is not None:
        wandb_run.finish()
    return results


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
