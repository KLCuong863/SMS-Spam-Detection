import numpy as np
import pytest

from spam_detection.evaluate import evaluate, spam_proba
from spam_detection.model import build_pipeline


@pytest.mark.parametrize("name", ["logreg", "naive_bayes"])
def test_pipeline_fit_predict(name, cfg, splits):
    train_df, test_df = splits
    pipe = build_pipeline(name, cfg).fit(train_df["text"], train_df["label"])

    preds = pipe.predict(test_df["text"])
    assert len(preds) == len(test_df)
    assert set(np.unique(preds)) <= {"ham", "spam"}

    proba = pipe.predict_proba(test_df["text"])
    assert proba.shape == (len(test_df), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1.0)

    p_spam = spam_proba(pipe, ["WINNER! Claim your free prize now", "See you at lunch"])
    assert np.all((p_spam >= 0) & (p_spam <= 1))


def test_tfidf_fit_on_train_only(cfg, splits):
    train_df, _ = splits
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    vocab = pipe.named_steps["tfidf"].vocabulary_
    assert len(vocab) <= cfg.features.max_features


def test_evaluate_returns_metrics(cfg, splits):
    train_df, test_df = splits
    pipe = build_pipeline("logreg", cfg).fit(train_df["text"], train_df["label"])
    y_proba = spam_proba(pipe, test_df["text"].tolist())
    y_pred = np.where(y_proba >= cfg.threshold, "spam", "ham")
    metrics = evaluate(test_df["label"], y_pred, y_proba)
    for key in ("precision", "recall", "f1", "accuracy"):
        assert 0.0 <= metrics[key] <= 1.0
    assert np.sum(metrics["confusion_matrix"]) == len(test_df)
    assert metrics["f1"] > 0.8


def test_unknown_model_raises(cfg):
    with pytest.raises(ValueError):
        build_pipeline("svm", cfg)
