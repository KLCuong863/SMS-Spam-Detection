"""Evaluation utilities: precision / recall / F1 for the spam class, confusion matrix."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from spam_detection import LABELS, POSITIVE_LABEL


def spam_proba(pipeline, texts: Sequence[str]) -> np.ndarray:
    """Return P(spam) for each text."""
    classes = list(pipeline.classes_)
    return pipeline.predict_proba(texts)[:, classes.index(POSITIVE_LABEL)]


def predict_with_threshold(pipeline, texts: Sequence[str], threshold: float) -> np.ndarray:
    proba = spam_proba(pipeline, texts)
    return np.where(proba >= threshold, POSITIVE_LABEL, "ham")


def evaluate(pipeline, X_test, y_test, threshold: float = 0.5) -> tuple[dict, pd.DataFrame]:
    """Compute metrics on the test set. Accuracy is reported for reference only."""
    y_pred = predict_with_threshold(pipeline, list(X_test), threshold)
    metrics = {
        "precision_spam": float(precision_score(y_test, y_pred, pos_label=POSITIVE_LABEL)),
        "recall_spam": float(recall_score(y_test, y_pred, pos_label=POSITIVE_LABEL)),
        "f1_spam": float(f1_score(y_test, y_pred, pos_label=POSITIVE_LABEL)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "threshold": float(threshold),
        "n_test": int(len(y_test)),
    }
    cm = confusion_matrix(y_test, y_pred, labels=list(LABELS))
    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{lbl}" for lbl in LABELS],
        columns=[f"pred_{lbl}" for lbl in LABELS],
    )
    return metrics, cm_df


def save_confusion_matrix(cm_df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cm_df.to_csv(path)
    return path
