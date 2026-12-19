"""3-class evaluation utilities: metrics, threshold selection on val, learning curve, and report."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import label_binarize

from spam_detection import HAM_LABEL, LABELS, THREAT_LABELS


def predict_proba_matrix(pipeline, texts: Sequence[str]) -> np.ndarray:
    """Return an ``(n_samples, len(LABELS))`` probability matrix aligned to ``LABELS``."""
    raw = np.asarray(pipeline.predict_proba(texts), dtype=float)
    classes = list(pipeline.classes_)
    aligned = np.zeros((raw.shape[0], len(LABELS)), dtype=float)
    for dst_idx, lbl in enumerate(LABELS):
        if lbl in classes:
            aligned[:, dst_idx] = raw[:, classes.index(lbl)]
    return aligned


def threat_proba(proba_matrix: np.ndarray) -> np.ndarray:
    """Return combined malicious probability ``P(spam) + P(smishing)``."""
    mat = np.asarray(proba_matrix, dtype=float)
    threat_indices = [LABELS.index(lbl) for lbl in THREAT_LABELS]
    return np.clip(mat[:, threat_indices].sum(axis=1), 0.0, 1.0)


def predict_with_threshold(proba_matrix: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Predict ``ham``, ``spam``, or ``smishing`` using a threat probability threshold.

    If ``P(spam) + P(smishing) >= threshold``, selects the higher-probability threat class
    (``spam`` vs ``smishing``); otherwise predicts ``ham``.
    """
    mat = np.asarray(proba_matrix, dtype=float)
    p_threat = threat_proba(mat)
    spam_idx = LABELS.index("spam")
    smish_idx = LABELS.index("smishing")
    best_threat = np.where(mat[:, smish_idx] >= mat[:, spam_idx], "smishing", "spam")
    return np.where(p_threat >= float(threshold), best_threat, HAM_LABEL)


def evaluate(y_true, y_pred, y_proba=None) -> dict[str, Any]:
    """Compute 3-class macro/weighted/per-class metrics, probability metrics, and 3x3 CM."""
    y_true_arr = np.asarray(y_true, dtype=str)
    y_pred_arr = np.asarray(y_pred, dtype=str)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(LABELS))
    ham_idx = LABELS.index(HAM_LABEL)
    ham_total = int(cm[ham_idx].sum())
    ham_tn = int(cm[ham_idx, ham_idx])
    ham_specificity = float(ham_tn / ham_total) if ham_total > 0 else 0.0

    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=list(LABELS), zero_division=0
    )
    per_class = {
        lbl: {
            "precision": float(prec_arr[i]),
            "recall": float(rec_arr[i]),
            "f1": float(f1_arr[i]),
            "support": int(sup_arr[i]),
        }
        for i, lbl in enumerate(LABELS)
    }

    roc_auc_ovr = None
    pr_auc_macro = None
    logloss = None
    if y_proba is not None:
        probs = np.asarray(y_proba, dtype=float)
        y_bin = label_binarize(y_true_arr, classes=list(LABELS))
        present_cols = [i for i in range(len(LABELS)) if 0 < y_bin[:, i].sum() < len(y_true_arr)]
        if len(present_cols) == len(LABELS):
            roc_auc_ovr = float(roc_auc_score(y_bin, probs, average="macro", multi_class="ovr"))
            pr_auc_macro = float(average_precision_score(y_bin, probs, average="macro"))
        elif present_cols:
            roc_auc_ovr = float(
                np.mean([roc_auc_score(y_bin[:, i], probs[:, i]) for i in present_cols])
            )
            pr_auc_macro = float(
                np.mean([average_precision_score(y_bin[:, i], probs[:, i]) for i in present_cols])
            )
        # Pass y_bin (aligned to LABELS order) because sklearn log_loss sorts string labels
        logloss = float(log_loss(y_bin, probs))

    return {
        "macro_precision": float(
            precision_score(
                y_true_arr, y_pred_arr, labels=list(LABELS), average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true_arr, y_pred_arr, labels=list(LABELS), average="macro", zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(y_true_arr, y_pred_arr, labels=list(LABELS), average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(
                y_true_arr, y_pred_arr, labels=list(LABELS), average="weighted", zero_division=0
            )
        ),
        "ham_specificity": ham_specificity,
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "roc_auc_ovr": roc_auc_ovr,
        "pr_auc_macro": pr_auc_macro,
        "log_loss": logloss,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def threshold_sweep(
    y_true,
    proba_matrix: np.ndarray,
    thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.6),
) -> list[dict[str, Any]]:
    """Evaluate 3-class metrics across threat-probability thresholds (no retraining)."""
    ham_idx = LABELS.index(HAM_LABEL)
    rows: list[dict[str, Any]] = []
    for thr in thresholds:
        y_pred = predict_with_threshold(proba_matrix, threshold=float(thr))
        m = evaluate(y_true, y_pred)
        cm = m["confusion_matrix"]
        ham_fp = int(sum(cm[ham_idx]) - cm[ham_idx][ham_idx])
        threat_fn = int(sum(cm[i][ham_idx] for i in range(len(LABELS)) if i != ham_idx))
        rows.append(
            {
                "threshold": round(float(thr), 2),
                "macro_f1": m["macro_f1"],
                "ham_specificity": m["ham_specificity"],
                "spam_f1": m["per_class"]["spam"]["f1"],
                "smishing_f1": m["per_class"]["smishing"]["f1"],
                "ham_fp": ham_fp,
                "threat_fn": threat_fn,
            }
        )
    return rows


def select_best_threshold(
    y_val,
    proba_val: np.ndarray,
    thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.6),
    min_ham_specificity: float = 0.98,
    fallback: float = 0.5,
) -> tuple[float, list[dict[str, Any]]]:
    """Select the highest macro-F1 threshold on ``val`` satisfying ``min_ham_specificity``."""
    rows = threshold_sweep(y_val, proba_val, thresholds)
    eligible = [r for r in rows if r["ham_specificity"] >= float(min_ham_specificity)]
    pool = eligible if eligible else rows
    if not pool:
        return float(fallback), rows
    best = max(pool, key=lambda r: (r["macro_f1"], r["ham_specificity"]))
    return float(best["threshold"]), rows


def compute_learning_curve(
    pipeline_factory: Callable[[], object],
    train_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    threshold: float = 0.5,
    fractions: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate 3-class metrics across increasing stratified subsets of ``train_df``."""
    rows: list[dict[str, Any]] = []
    eval_texts = eval_df["text"].tolist()
    eval_labels = eval_df["label"]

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
        proba_mat = predict_proba_matrix(pipe, eval_texts)
        y_pred = predict_with_threshold(proba_mat, threshold=threshold)
        m = evaluate(eval_labels, y_pred, proba_mat)
        rows.append(
            {
                "fraction": round(frac_f, 2),
                "n_train": int(len(subset)),
                "n_spam_train": int((subset["label"] == "spam").sum()),
                "n_smishing_train": int((subset["label"] == "smishing").sum()),
                "macro_f1": m["macro_f1"],
                "ham_specificity": m["ham_specificity"],
                "spam_f1": m["per_class"]["spam"]["f1"],
                "smishing_f1": m["per_class"]["smishing"]["f1"],
                "pr_auc_macro": m["pr_auc_macro"],
            }
        )
    return rows


def save_confusion_matrix(cm: Sequence[Sequence[int]], path: str | Path) -> Path:
    """Save a 3x3 confusion matrix to CSV with labelled rows and columns."""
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


def save_evaluation_report(summary: dict[str, Any], path: str | Path) -> Path:
    """Write a human-readable Markdown evaluation report for 3-class SMS classification."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = summary.get("results", {})
    serve_model = summary.get("serve_model", "N/A")
    threshold = summary.get("selected_threshold")
    if threshold is None:
        threshold = next((r.get("threshold") for r in results.values()), None)

    cleaning = summary.get("cleaning") or {}
    manifest = summary.get("data_manifest") or {}

    lines = [
        "# Evaluation Report – 3-Class SMS Spam & Smishing Detection",
        "",
        "## Run Metadata",
        f"- **Timestamp (UTC):** {summary.get('timestamp', 'N/A')}",
        f"- **Run ID:** `{summary.get('run_id', 'N/A')}`",
        f"- **Seed:** {summary.get('seed', 'N/A')}",
        f"- **Classes:** {', '.join(f'`{lbl}`' for lbl in LABELS)}",
        f"- **Split (Train / Val / Test):** "
        f"{summary.get('n_train', 'N/A')} / {summary.get('n_val', 'N/A')} / "
        f"{summary.get('n_test', 'N/A')}",
        f"- **Threat threshold (`P(spam)+P(smishing)`):** "
        f"{threshold if threshold is not None else 'N/A'}",
        f"- **Served model:** `{serve_model}`",
    ]
    if manifest.get("fingerprint_sha256"):
        lines.append(
            f"- **Data fingerprint (SHA-256):** `{manifest['fingerprint_sha256'][:16]}...`"
        )

    if cleaning:
        lines.extend(
            [
                "",
                "## Data Cleaning Summary",
                f"- Raw input rows: **{cleaning.get('n_input_rows', 'N/A')}** → "
                f"Clean unique rows: **{cleaning.get('n_output_rows', 'N/A')}**",
                f"- Exact duplicates removed: **{cleaning.get('n_exact_duplicates_removed', 0)}**",
                f"- Cross-source `uci:spam → smishing` refined: "
                f"**{cleaning.get('n_cross_source_spam_to_smishing_refined', 0)}**",
                f"- Ambiguous label-conflict rows dropped: "
                f"**{cleaning.get('n_label_conflict_rows_dropped', 0)}**",
            ]
        )

    lines.extend(
        [
            "",
            "## Model Comparison (Held-out Test Set)",
            "",
            "| Model | **Macro-F1** | Weighted-F1 | Ham Specificity | Spam F1 | Smishing F1 "
            "| ROC-AUC (OvR) | PR-AUC (Macro) | Log Loss | Accuracy |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for name, m in results.items():
        per = m.get("per_class") or {}
        lines.append(
            f"| `{name}` | "
            f"**{_fmt_metric(m.get('macro_f1'))}** | "
            f"{_fmt_metric(m.get('weighted_f1'))} | "
            f"{_fmt_metric(m.get('ham_specificity'))} | "
            f"{_fmt_metric((per.get('spam') or {}).get('f1'))} | "
            f"{_fmt_metric((per.get('smishing') or {}).get('f1'))} | "
            f"{_fmt_metric(m.get('roc_auc_ovr'))} | "
            f"{_fmt_metric(m.get('pr_auc_macro'))} | "
            f"{_fmt_metric(m.get('log_loss'))} | "
            f"{_fmt_metric(m.get('accuracy'))} |"
        )

    # Per-class table for served model
    serve_metrics = results.get(serve_model)
    if serve_metrics and serve_metrics.get("per_class"):
        lines.extend(
            [
                "",
                f"## Per-Class Breakdown (`{serve_model}` on Test Set)",
                "",
                "| Class | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for lbl in LABELS:
            cls_m = serve_metrics["per_class"].get(lbl, {})
            lines.append(
                f"| `{lbl}` | "
                f"{_fmt_metric(cls_m.get('precision'))} | "
                f"{_fmt_metric(cls_m.get('recall'))} | "
                f"**{_fmt_metric(cls_m.get('f1'))}** | "
                f"{cls_m.get('support', 0)} |"
            )

        cm = serve_metrics.get("confusion_matrix")
        if cm and len(cm) == len(LABELS):
            lines.extend(
                [
                    "",
                    f"## 3x3 Confusion Matrix (`{serve_model}` on Test Set)",
                    "",
                    "| True \\ Pred | `ham` | `spam` | `smishing` |",
                    "|---|---:|---:|---:|",
                ]
            )
            for idx, lbl in enumerate(LABELS):
                lines.append(f"| **`{lbl}`** | {cm[idx][0]} | {cm[idx][1]} | {cm[idx][2]} |")

    sweep = summary.get("threshold_sweep") or []
    if sweep:
        lines.extend(
            [
                "",
                f"## Validation Threshold Sensitivity (`{serve_model}`)",
                "",
                "| Threshold | **Macro-F1** | Ham Specificity | Spam F1 | Smishing F1 "
                "| Ham FP | Threat FN |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in sweep:
            lines.append(
                f"| {row['threshold']:.2f} | "
                f"**{_fmt_metric(row.get('macro_f1'))}** | "
                f"{_fmt_metric(row.get('ham_specificity'))} | "
                f"{_fmt_metric(row.get('spam_f1'))} | "
                f"{_fmt_metric(row.get('smishing_f1'))} | "
                f"{row.get('ham_fp', 0)} | {row.get('threat_fn', 0)} |"
            )

    lc = summary.get("learning_curve") or []
    if lc:
        lines.extend(
            [
                "",
                f"## Learning Curve (`{serve_model}`)",
                "",
                "| Train % | Train rows | Spam rows | Smishing rows | **Macro-F1** "
                "| Ham Specificity | PR-AUC (Macro) |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in lc:
            pct = int(round(float(row["fraction"]) * 100))
            lines.append(
                f"| {pct}% | {row['n_train']} | {row['n_spam_train']} | "
                f"{row['n_smishing_train']} | "
                f"**{_fmt_metric(row.get('macro_f1'))}** | "
                f"{_fmt_metric(row.get('ham_specificity'))} | "
                f"{_fmt_metric(row.get('pr_auc_macro'))} |"
            )

    if results:
        best_name, best_m = max(
            results.items(),
            key=lambda item: item[1].get("macro_f1", float("-inf")),
        )
        lines.extend(
            [
                "",
                "## Summary",
                f"- Highest **Macro-F1**: `{best_name}` ({_fmt_metric(best_m.get('macro_f1'))}, "
                f"Ham Specificity={_fmt_metric(best_m.get('ham_specificity'))}, "
                f"PR-AUC={_fmt_metric(best_m.get('pr_auc_macro'))}).",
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
