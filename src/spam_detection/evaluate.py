"""Evaluation utilities: classification metrics, confusion matrix, and report export."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit

from spam_detection import LABELS, POSITIVE_LABEL


def spam_proba(pipeline, texts: Sequence[str]) -> np.ndarray:
    """Return P(spam) for each text."""
    classes = list(pipeline.classes_)
    return pipeline.predict_proba(texts)[:, classes.index(POSITIVE_LABEL)]


def evaluate(y_true, y_pred, y_proba=None) -> dict:
    """Compute spam-class metrics, probability metrics (when given), and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    roc_auc = None
    pr_auc = None
    logloss = None
    if y_proba is not None:
        y_true_bin = np.asarray(y_true) == POSITIVE_LABEL
        probs = np.asarray(y_proba, dtype=float)
        if len(np.unique(y_true_bin)) == 2:
            roc_auc = float(roc_auc_score(y_true_bin, probs))
        if y_true_bin.any():
            pr_auc = float(average_precision_score(y_true_bin, probs))
        logloss = float(log_loss(y_true_bin, probs, labels=[False, True]))

    return {
        "precision": float(
            precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "recall": float(recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
        "specificity": specificity,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "log_loss": logloss,
        "confusion_matrix": cm.tolist(),
    }


def threshold_sweep(
    y_true,
    y_proba: Sequence[float],
    thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.6),
) -> list[dict]:
    """Evaluate precision, recall, F1, FP, and FN across decision thresholds (no retraining)."""
    probs = np.asarray(y_proba, dtype=float)
    rows: list[dict] = []
    for thr in thresholds:
        y_pred = np.where(probs >= float(thr), POSITIVE_LABEL, LABELS[0])
        m = evaluate(y_true, y_pred)
        tn, fp = m["confusion_matrix"][0]
        fn, tp = m["confusion_matrix"][1]
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "precision_spam": m["precision"],
                "recall_spam": m["recall"],
                "f1_spam": m["f1"],
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "tn": int(tn),
            }
        )
    return rows


def compute_learning_curve(
    pipeline_factory: Callable[[], object],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    threshold: float = 0.5,
    fractions: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    seed: int = 42,
) -> list[dict]:
    """Evaluate metrics across increasing stratified subsets of ``train_df``."""
    rows: list[dict] = []
    test_texts = test_df["text"].tolist()
    test_labels = test_df["label"]

    for frac in fractions:
        frac_f = float(frac)
        if frac_f < 1.0:
            splitter = StratifiedShuffleSplit(n_splits=1, train_size=frac_f, random_state=seed)
            idx, _ = next(splitter.split(train_df, train_df["label"]))
            subset = train_df.iloc[idx]
        else:
            subset = train_df

        pipe = pipeline_factory()
        pipe.fit(subset["text"], subset["label"])
        y_proba = spam_proba(pipe, test_texts)
        y_pred = np.where(y_proba >= threshold, POSITIVE_LABEL, LABELS[0])
        m = evaluate(test_labels, y_pred, y_proba)
        rows.append(
            {
                "fraction": round(frac_f, 2),
                "n_train": int(len(subset)),
                "n_spam_train": int((subset["label"] == POSITIVE_LABEL).sum()),
                "precision_spam": m["precision"],
                "recall_spam": m["recall"],
                "f1_spam": m["f1"],
                "pr_auc": m["pr_auc"],
            }
        )
    return rows


def save_confusion_matrix(cm: Sequence[Sequence[int]], path: str | Path) -> Path:
    """Save a 2x2 confusion matrix to CSV with labelled rows and columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{lbl}" for lbl in LABELS],
        columns=[f"pred_{lbl}" for lbl in LABELS],
    )
    cm_df.to_csv(path)
    return path


def _fmt_metric(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "N/A"


def save_evaluation_report(summary: dict, path: str | Path) -> Path:
    """Write a human-readable Markdown evaluation report comparing all trained models."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict] = summary.get("results", {})
    serve_model = summary.get("serve_model", "N/A")
    threshold = next((r.get("threshold") for r in results.values()), None)

    lines = [
        "# Evaluation Report – SMS Spam Detection",
        "",
        "## Run Metadata",
        f"- **Timestamp (UTC):** {summary.get('timestamp', 'N/A')}",
        f"- **Seed:** {summary.get('seed', 'N/A')}",
        f"- **Train / Test samples:** "
        f"{summary.get('n_train', 'N/A')} / {summary.get('n_test', 'N/A')}",
        f"- **Decision threshold P(spam):** {threshold if threshold is not None else 'N/A'}",
        f"- **Served model:** `{serve_model}`",
        "",
        "## Model Comparison",
        "",
        "| Model | Precision (spam) | Recall (spam) | F1 (spam) | Specificity (ham) "
        "| ROC-AUC | PR-AUC | Log Loss | Accuracy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for name, m in results.items():
        lines.append(
            f"| `{name}` | "
            f"{_fmt_metric(m.get('precision_spam'))} | "
            f"{_fmt_metric(m.get('recall_spam'))} | "
            f"**{_fmt_metric(m.get('f1_spam'))}** | "
            f"{_fmt_metric(m.get('specificity'))} | "
            f"{_fmt_metric(m.get('roc_auc'))} | "
            f"{_fmt_metric(m.get('pr_auc'))} | "
            f"{_fmt_metric(m.get('log_loss'))} | "
            f"{_fmt_metric(m.get('accuracy'))} |"
        )

    lines.extend(
        [
            "",
            "## Confusion Matrix Breakdown",
            "",
            "| Model | TN (`ham→ham`) | FP (`ham→spam`) | FN (`spam→ham`) | TP (`spam→spam`) |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for name, m in results.items():
        cm = m.get("confusion_matrix", [[0, 0], [0, 0]])
        tn, fp = cm[0]
        fn, tp = cm[1]
        lines.append(f"| `{name}` | {tn} | {fp} | {fn} | {tp} |")

    sweep = summary.get("threshold_sweep") or []
    if sweep:
        lines.extend(
            [
                "",
                f"## Threshold Sensitivity (`{serve_model}`)",
                "",
                "| Threshold | Precision (spam) | Recall (spam) | F1 (spam) "
                "| FP (`ham→spam`) | FN (`spam→ham`) |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sweep:
            lines.append(
                f"| {row['threshold']:.2f} | "
                f"{_fmt_metric(row.get('precision_spam'))} | "
                f"{_fmt_metric(row.get('recall_spam'))} | "
                f"**{_fmt_metric(row.get('f1_spam'))}** | "
                f"{row.get('fp', 0)} | {row.get('fn', 0)} |"
            )

    lc = summary.get("learning_curve") or []
    if lc:
        lines.extend(
            [
                "",
                f"## Learning Curve (`{serve_model}`)",
                "",
                "| Train % | Train rows | Spam rows | Precision (spam) "
                "| Recall (spam) | F1 (spam) | PR-AUC |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in lc:
            pct = int(round(float(row["fraction"]) * 100))
            lines.append(
                f"| {pct}% | {row['n_train']} | {row['n_spam_train']} | "
                f"{_fmt_metric(row.get('precision_spam'))} | "
                f"{_fmt_metric(row.get('recall_spam'))} | "
                f"**{_fmt_metric(row.get('f1_spam'))}** | "
                f"{_fmt_metric(row.get('pr_auc'))} |"
            )

    if results:
        best_name, best_m = max(
            results.items(),
            key=lambda item: item[1].get("f1_spam", float("-inf")),
        )
        lines.extend(
            [
                "",
                "## Summary",
                f"- Highest **F1 (spam)**: `{best_name}` ({_fmt_metric(best_m.get('f1_spam'))}, "
                f"PR-AUC={_fmt_metric(best_m.get('pr_auc'))}, "
                f"ROC-AUC={_fmt_metric(best_m.get('roc_auc'))}).",
                f"- Configured serving model: `{serve_model}`.",
            ]
        )
        promo = summary.get("promotion")
        if promo:
            status_txt = "PROMOTED" if promo.get("promoted") else "REJECTED"
            lines.append(
                f"- Promotion gate (`{promo.get('metric')}`): **{status_txt}** — "
                f"{promo.get('reason', '')}."
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
