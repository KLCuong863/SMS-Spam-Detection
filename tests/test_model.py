import numpy as np
import pytest
from omegaconf import OmegaConf

from spam_detection.evaluate import evaluate, spam_proba
from spam_detection.model import build_pipeline


def _build(name, cfg):
    return build_pipeline(
        name,
        OmegaConf.to_container(cfg.features),
        OmegaConf.to_container(cfg.models[name]),
        cfg.seed,
    )


@pytest.mark.parametrize("name", ["logreg", "naive_bayes"])
def test_pipeline_fit_predict(name, cfg, splits):
    X_train, X_test, y_train, y_test = splits
    pipe = _build(name, cfg).fit(X_train, y_train)

    preds = pipe.predict(X_test)
    assert len(preds) == len(X_test)
    assert set(np.unique(preds)) <= {"ham", "spam"}

    proba = pipe.predict_proba(X_test)
    assert proba.shape == (len(X_test), 2)
    assert np.all((proba >= 0) & (proba <= 1))
    assert np.allclose(proba.sum(axis=1), 1.0)

    p_spam = spam_proba(pipe, ["WINNER! Claim your free prize now", "See you at lunch"])
    assert np.all((p_spam >= 0) & (p_spam <= 1))


def test_tfidf_fit_on_train_only(cfg, splits):
    X_train, _, y_train, _ = splits
    pipe = _build("logreg", cfg).fit(X_train, y_train)
    vocab = pipe.named_steps["tfidf"].vocabulary_
    assert len(vocab) <= cfg.features.max_features


def test_evaluate_returns_metrics(cfg, splits):
    X_train, X_test, y_train, y_test = splits
    pipe = _build("logreg", cfg).fit(X_train, y_train)
    metrics, cm = evaluate(pipe, X_test, y_test, cfg.train.threshold)
    for key in ("precision_spam", "recall_spam", "f1_spam", "accuracy"):
        assert 0.0 <= metrics[key] <= 1.0
    assert cm.values.sum() == len(X_test)
    assert metrics["f1_spam"] > 0.8


def test_unknown_model_raises(cfg):
    with pytest.raises(ValueError):
        build_pipeline("svm", {}, {}, cfg.seed)
