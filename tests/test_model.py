import numpy as np
import pytest

from spam_detection.data import split
from spam_detection.evaluate import (
    compute_learning_curve,
    evaluate,
    save_evaluation_report,
    spam_proba,
    threshold_sweep,
)
from spam_detection.model import build_pipeline


@pytest.mark.parametrize("name", ["logreg", "naive_bayes"])
def test_pipeline_fit_predict_and_proba(name, small_df, cfg):
    train_df, test_df = split(small_df, test_size=cfg.test_size, seed=cfg.seed)
    pipe = build_pipeline(name, cfg).fit(train_df["text"], train_df["label"])

    preds = pipe.predict(test_df["text"])
    assert len(preds) == len(test_df)
    assert set(np.unique(preds)) <= {"ham", "spam"}

    proba = pipe.predict_proba(test_df["text"])
    assert proba.shape == (len(test_df), 2)
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_evaluate_returns_expected_dict(small_df, cfg):
    train_df, test_df = split(small_df, test_size=cfg.test_size, seed=cfg.seed)
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    y_proba = spam_proba(pipe, test_df["text"].tolist())
    y_pred = np.where(y_proba >= cfg.threshold, "spam", "ham")

    metrics = evaluate(test_df["label"], y_pred, y_proba)
    assert set(metrics) == {
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
        "roc_auc",
        "pr_auc",
        "log_loss",
        "confusion_matrix",
    }
    for key in ("precision", "recall", "f1", "specificity", "accuracy", "roc_auc", "pr_auc"):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["log_loss"] >= 0.0
    assert np.sum(metrics["confusion_matrix"]) == len(test_df)


def test_evaluate_without_proba_sets_prob_metrics_none(small_df, cfg):
    train_df, test_df = split(small_df, test_size=cfg.test_size, seed=cfg.seed)
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    y_pred = pipe.predict(test_df["text"])

    metrics = evaluate(test_df["label"], y_pred)
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert metrics["log_loss"] is None


def test_save_evaluation_report_writes_markdown(tmp_path):
    summary = {
        "timestamp": "2026-12-18T00:00:00+00:00",
        "seed": 42,
        "n_train": 80,
        "n_test": 20,
        "serve_model": "logreg",
        "results": {
            "logreg": {
                "precision_spam": 0.95,
                "recall_spam": 0.90,
                "f1_spam": 0.9243,
                "specificity": 0.99,
                "roc_auc": 0.98,
                "pr_auc": 0.96,
                "log_loss": 0.12,
                "accuracy": 0.97,
                "threshold": 0.5,
                "confusion_matrix": [[17, 0], [1, 2]],
            }
        },
        "threshold_sweep": [
            {
                "threshold": 0.3,
                "precision_spam": 0.90,
                "recall_spam": 0.95,
                "f1_spam": 0.9243,
                "fp": 1,
                "fn": 1,
            },
            {
                "threshold": 0.5,
                "precision_spam": 0.95,
                "recall_spam": 0.90,
                "f1_spam": 0.9243,
                "fp": 0,
                "fn": 1,
            },
        ],
        "learning_curve": [
            {
                "fraction": 0.5,
                "n_train": 40,
                "n_spam_train": 6,
                "precision_spam": 0.90,
                "recall_spam": 0.85,
                "f1_spam": 0.8743,
                "pr_auc": 0.92,
            },
            {
                "fraction": 1.0,
                "n_train": 80,
                "n_spam_train": 12,
                "precision_spam": 0.95,
                "recall_spam": 0.90,
                "f1_spam": 0.9243,
                "pr_auc": 0.96,
            },
        ],
        "promotion": {
            "metric": "f1_spam",
            "promoted": True,
            "reason": "No production model yet -> promote candidate",
        },
    }
    report_path = save_evaluation_report(summary, tmp_path / "evaluation_report.md")
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "# Evaluation Report" in content
    assert "`logreg`" in content
    assert "0.9243" in content
    assert "| `logreg` | 17 | 0 | 1 | 2 |" in content
    assert "## Threshold Sensitivity" in content
    assert "## Learning Curve" in content
    assert "| 50% | 40 | 6 |" in content
    assert "PROMOTED" in content


def test_compute_learning_curve_returns_rows_for_each_fraction(small_df, cfg):
    train_df, test_df = split(small_df, test_size=cfg.test_size, seed=cfg.seed)
    rows = compute_learning_curve(
        lambda: build_pipeline("logreg", cfg),
        train_df,
        test_df,
        threshold=cfg.threshold,
        fractions=(0.5, 1.0),
        seed=cfg.seed,
    )
    assert [r["fraction"] for r in rows] == [0.5, 1.0]
    assert rows[0]["n_train"] < rows[1]["n_train"]
    assert rows[1]["n_train"] == len(train_df)
    for row in rows:
        assert 0.0 <= row["f1_spam"] <= 1.0
        assert 0.0 <= row["pr_auc"] <= 1.0


def test_threshold_sweep_returns_rows_for_each_threshold(small_df, cfg):
    train_df, test_df = split(small_df, test_size=cfg.test_size, seed=cfg.seed)
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    y_proba = spam_proba(pipe, test_df["text"].tolist())

    rows = threshold_sweep(test_df["label"], y_proba, thresholds=(0.3, 0.5, 0.7))
    assert [r["threshold"] for r in rows] == [0.3, 0.5, 0.7]
    for row in rows:
        assert 0.0 <= row["precision_spam"] <= 1.0
        assert 0.0 <= row["recall_spam"] <= 1.0
        assert 0.0 <= row["f1_spam"] <= 1.0
        assert row["tn"] + row["fp"] + row["fn"] + row["tp"] == len(test_df)


def test_unknown_model_raises(cfg):
    with pytest.raises(ValueError, match="Unknown model"):
        build_pipeline("svm", cfg)
