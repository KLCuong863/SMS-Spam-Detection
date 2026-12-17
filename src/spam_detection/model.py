"""Build TF-IDF + classifier pipelines."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

SUPPORTED_MODELS = ("logreg", "naive_bayes")


def build_vectorizer(features_cfg: Mapping[str, Any]) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=features_cfg.get("max_features"),
        ngram_range=tuple(features_cfg.get("ngram_range", (1, 1))),
        lowercase=features_cfg.get("lowercase", True),
        sublinear_tf=features_cfg.get("sublinear_tf", False),
    )


def build_classifier(model_name: str, model_cfg: Mapping[str, Any], seed: int):
    if model_name == "logreg":
        return LogisticRegression(
            C=model_cfg.get("C", 1.0),
            max_iter=model_cfg.get("max_iter", 1000),
            random_state=seed,
        )
    if model_name == "naive_bayes":
        return MultinomialNB(alpha=model_cfg.get("alpha", 1.0))
    raise ValueError(f"Unknown model '{model_name}'. Supported: {SUPPORTED_MODELS}")


def build_pipeline(
    model_name: str,
    features_cfg: Mapping[str, Any],
    model_cfg: Mapping[str, Any],
    seed: int,
) -> Pipeline:
    """Return a ``Pipeline(tfidf -> clf)``. TF-IDF is fit only when the pipeline is fit."""
    return Pipeline(
        [
            ("tfidf", build_vectorizer(features_cfg)),
            ("clf", build_classifier(model_name, model_cfg, seed)),
        ]
    )
