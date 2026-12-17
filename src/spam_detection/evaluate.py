"""Evaluation utilities: precision, recall, F1 (spam class) and confusion matrix."""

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


def evaluate(y_true, y_pred, y_proba=None) -> dict:
    """Compute metrics for the spam class and confusion matrix (no console output)."""
    cm = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    return {
        "precision": float(precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL)),
        "recall": float(recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL)),
        "f1": float(f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "confusion_matrix": cm.tolist(),
    }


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
