"""Build TF-IDF + classifier pipelines."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from omegaconf import DictConfig, OmegaConf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

SUPPORTED_MODELS = ("logreg", "naive_bayes")


def _to_dict(section: Any) -> dict[str, Any]:
    if section is None:
        return {}
    if isinstance(section, DictConfig):
        return OmegaConf.to_container(section, resolve=True)
    if isinstance(section, Mapping):
        return dict(section)
    raise TypeError(f"Unsupported config type: {type(section).__name__}")


def build_pipeline(name: str, cfg: Any) -> Pipeline:
    """Build ``Pipeline([("tfidf", TfidfVectorizer), ("clf", classifier)])``.

    ``name`` must be one of ``{"logreg", "naive_bayes"}``.
    ``cfg`` is the root Hydra/OmegaConf config (or equivalent mapping) containing
    ``features``, ``models``, and ``seed``.
    """
    features_cfg = _to_dict(cfg.get("features") if isinstance(cfg, Mapping) else None)
    models_cfg = _to_dict(cfg.get("models") if isinstance(cfg, Mapping) else None)
    seed = int(cfg.get("seed", 42) if isinstance(cfg, Mapping) else 42)

    vectorizer = TfidfVectorizer(
        max_features=features_cfg.get("max_features"),
        ngram_range=tuple(features_cfg.get("ngram_range", (1, 1))),
        lowercase=features_cfg.get("lowercase", True),
        sublinear_tf=features_cfg.get("sublinear_tf", False),
    )

    if name == "logreg":
        model_cfg = models_cfg.get("logreg", {})
        clf = LogisticRegression(
            C=model_cfg.get("C", 1.0),
            max_iter=model_cfg.get("max_iter", 1000),
            random_state=seed,
        )
    elif name == "naive_bayes":
        model_cfg = models_cfg.get("naive_bayes", models_cfg.get("nb", {}))
        clf = MultinomialNB(alpha=model_cfg.get("alpha", 1.0))
    else:
        raise ValueError(f"Unknown model '{name}'. Supported: {SUPPORTED_MODELS}")

    return Pipeline([("tfidf", vectorizer), ("clf", clf)])
