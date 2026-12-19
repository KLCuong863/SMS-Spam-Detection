import numpy as np
import pytest

from spam_detection import LABELS
from spam_detection.data import split_train_val_test
from spam_detection.evaluate import (
    compute_learning_curve,
    evaluate,
    predict_proba_matrix,
    predict_with_threshold,
    save_evaluation_report,
    select_best_threshold,
    threshold_sweep,
)
from spam_detection.model import build_pipeline


@pytest.mark.parametrize("name", ["logreg", "naive_bayes"])
def test_pipeline_fit_predict_and_proba(name, small_df, cfg):
    train_df, _, test_df = split_train_val_test(
        small_df, val_size=cfg.val_size, test_size=cfg.test_size, seed=cfg.seed
    )
    pipe = build_pipeline(name, cfg).fit(train_df["text"], train_df["label"])

    preds = pipe.predict(test_df["text"])
    assert len(preds) == len(test_df)
    assert set(np.unique(preds)) <= set(LABELS)

    proba = predict_proba_matrix(pipe, test_df["text"].tolist())
    assert proba.shape == (len(test_df), len(LABELS))
    assert np.all((proba >= 0.0) & (proba <= 1.0))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_evaluate_returns_expected_3class_dict(small_df, cfg):
    train_df, _, test_df = split_train_val_test(
        small_df, val_size=cfg.val_size, test_size=cfg.test_size, seed=cfg.seed
    )
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    proba = predict_proba_matrix(pipe, test_df["text"].tolist())
    y_pred = predict_with_threshold(proba, threshold=cfg.threshold)

    metrics = evaluate(test_df["label"], y_pred, proba)
    assert set(metrics) == {
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "ham_specificity",
        "accuracy",
        "roc_auc_ovr",
        "pr_auc_macro",
        "log_loss",
        "per_class",
        "confusion_matrix",
    }
    for key in (
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "ham_specificity",
        "accuracy",
        "roc_auc_ovr",
        "pr_auc_macro",
    ):
        assert 0.0 <= metrics[key] <= 1.0
    assert 0.0 <= metrics["log_loss"] < 1.0
    assert set(metrics["per_class"]) == set(LABELS)
    assert np.asarray(metrics["confusion_matrix"]).shape == (3, 3)
    assert np.sum(metrics["confusion_matrix"]) == len(test_df)


def test_evaluate_without_proba_sets_prob_metrics_none(small_df, cfg):
    train_df, _, test_df = split_train_val_test(
        small_df, val_size=cfg.val_size, test_size=cfg.test_size, seed=cfg.seed
    )
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    y_pred = pipe.predict(test_df["text"])

    metrics = evaluate(test_df["label"], y_pred)
    assert metrics["roc_auc_ovr"] is None
    assert metrics["pr_auc_macro"] is None
    assert metrics["log_loss"] is None


def test_save_evaluation_report_writes_markdown(tmp_path):
    summary = {
        "timestamp": "2026-12-19T00:00:00+00:00",
        "run_id": "logreg_test",
        "seed": 42,
        "n_train": 84,
        "n_val": 18,
        "n_test": 18,
        "serve_model": "logreg",
        "selected_threshold": 0.5,
        "data_manifest": {"fingerprint_sha256": "abcdef1234567890" * 4},
        "cleaning": {
            "n_input_rows": 150,
            "n_output_rows": 120,
            "n_exact_duplicates_removed": 28,
            "n_cross_source_spam_to_smishing_refined": 10,
            "n_label_conflict_rows_dropped": 2,
        },
        "results": {
            "logreg": {
                "macro_f1": 0.9412,
                "weighted_f1": 0.9500,
                "ham_specificity": 0.9900,
                "roc_auc_ovr": 0.9910,
                "pr_auc_macro": 0.9750,
                "log_loss": 0.1100,
                "accuracy": 0.9444,
                "threshold": 0.5,
                "per_class": {
                    "ham": {"precision": 0.99, "recall": 0.99, "f1": 0.99, "support": 9},
                    "spam": {"precision": 0.92, "recall": 0.90, "f1": 0.91, "support": 5},
                    "smishing": {"precision": 0.93, "recall": 0.92, "f1": 0.925, "support": 4},
                },
                "confusion_matrix": [[9, 0, 0], [0, 4, 1], [0, 0, 4]],
            }
        },
        "threshold_sweep": [
            {
                "threshold": 0.4,
                "macro_f1": 0.9350,
                "ham_specificity": 0.9800,
                "spam_f1": 0.90,
                "smishing_f1": 0.92,
                "ham_fp": 1,
                "threat_fn": 0,
            },
            {
                "threshold": 0.5,
                "macro_f1": 0.9412,
                "ham_specificity": 0.9900,
                "spam_f1": 0.91,
                "smishing_f1": 0.925,
                "ham_fp": 0,
                "threat_fn": 0,
            },
        ],
        "learning_curve": [
            {
                "fraction": 0.5,
                "n_train": 42,
                "n_spam_train": 10,
                "n_smishing_train": 10,
                "macro_f1": 0.89,
                "ham_specificity": 0.98,
                "pr_auc_macro": 0.94,
            },
            {
                "fraction": 1.0,
                "n_train": 84,
                "n_spam_train": 21,
                "n_smishing_train": 21,
                "macro_f1": 0.9412,
                "ham_specificity": 0.99,
                "pr_auc_macro": 0.975,
            },
        ],
        "promotion": {
            "metric": "macro_f1",
            "promoted": True,
            "reason": "No production model yet -> promote candidate",
        },
    }
    report_path = save_evaluation_report(summary, tmp_path / "evaluation_report.md")
    assert report_path.exists()
    content = report_path.read_text(encoding="utf-8")
    assert "3-Class SMS Spam & Smishing Detection" in content
    assert "## Data Cleaning Summary" in content
    assert "## Per-Class Breakdown" in content
    assert "## 3x3 Confusion Matrix" in content
    assert "## Validation Threshold Sensitivity" in content
    assert "## Learning Curve" in content
    assert "0.9412" in content
    assert "PROMOTED" in content


def test_select_best_threshold_and_sweep(small_df, cfg):
    train_df, val_df, _ = split_train_val_test(
        small_df, val_size=cfg.val_size, test_size=cfg.test_size, seed=cfg.seed
    )
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    val_proba = predict_proba_matrix(pipe, val_df["text"].tolist())

    best_thr, rows = select_best_threshold(
        val_df["label"], val_proba, thresholds=(0.3, 0.5, 0.7), min_ham_specificity=0.95
    )
    assert best_thr in {0.3, 0.5, 0.7}
    assert [r["threshold"] for r in rows] == [0.3, 0.5, 0.7]

    sweep = threshold_sweep(val_df["label"], val_proba, thresholds=(0.3, 0.5))
    assert len(sweep) == 2


def test_compute_learning_curve_returns_rows_for_each_fraction(small_df, cfg):
    train_df, _, test_df = split_train_val_test(
        small_df, val_size=cfg.val_size, test_size=cfg.test_size, seed=cfg.seed
    )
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
        assert 0.0 <= row["macro_f1"] <= 1.0
        assert 0.0 <= row["pr_auc_macro"] <= 1.0


def test_unknown_model_raises(cfg):
    with pytest.raises(ValueError, match="Unknown model"):
        build_pipeline("svm", cfg)
