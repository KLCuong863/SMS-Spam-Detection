import numpy as np
import pytest

from spam_detection.data import split
from spam_detection.evaluate import evaluate, spam_proba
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
    assert set(metrics) == {"precision", "recall", "f1", "accuracy", "confusion_matrix"}
    for key in ("precision", "recall", "f1", "accuracy"):
        assert 0.0 <= metrics[key] <= 1.0
    assert np.sum(metrics["confusion_matrix"]) == len(test_df)


def test_unknown_model_raises(cfg):
    with pytest.raises(ValueError, match="Unknown model"):
        build_pipeline("svm", cfg)
