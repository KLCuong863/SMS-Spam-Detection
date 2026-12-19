"""Two-layer SMS preprocessing pipeline (offline dataset cleaning + online Transformer).

Layer 1 (Offline, before train/val/test split):
    - Filter valid labels (ham / spam / smishing)
    - HTML unescape, Unicode NFKC, whitespace normalization, min-length filter
    - Exact-text deduplication & principled label-conflict resolution
      (3-class sources such as Mendeley/incoming supersede coarse 2-class UCI spam
      when the exact same text is refined into smishing; genuine conflicts are dropped)
    - Persists ``data/processed/{train,val,test}.csv`` and ``reports/cleaning_report.json``

Layer 2 (Online, embedded inside ``sklearn.Pipeline``):
    - ``TextPreprocessor`` (scikit-learn Transformer) normalizes HTML, Unicode, URLs,
      emails, phone numbers/shortcodes, money expressions, placeholders, and numbers
      identically during both training and FastAPI inference (zero train-serve skew).
"""

from __future__ import annotations

import html
import json
import logging
import re
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import OmegaConf
from sklearn.base import BaseEstimator, TransformerMixin

from spam_detection import LABELS
from spam_detection.data import load_all_sources, split_train_val_test

logger = logging.getLogger(__name__)

URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\b(?:bit\.ly|tinyurl\.com|goo\.gl|t\.co)/\S+)",
    re.IGNORECASE,
)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
MONEY_RE = re.compile(
    r"(?:[£$€]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:gbp|usd|eur|pounds?|dollars?|p/min|p/msg)\b)",
    re.IGNORECASE,
)
PHONE_RE = re.compile(
    r"(?:\+?\d[\d\-\s().]{6,}\d|\b0[789]\d{8,10}\b|\b\d{5,6}\b)",
)
PLACEHOLDER_RE = re.compile(r"<(?:#|decimal|time|url|email|phone|name)>", re.IGNORECASE)
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
WHITESPACE_RE = re.compile(r"\s+")

# Sources that provide fine-grained 3-class labels (ham / spam / smishing)
FINE_GRAINED_SOURCES = ("mendeley",)


def normalize_raw_text(
    text: str,
    *,
    unescape_html: bool = True,
    normalize_unicode: bool = True,
) -> str:
    """Clean raw SMS string for dataset-level deduplication and storage."""
    out = "" if text is None else str(text)
    if unescape_html:
        out = html.unescape(out)
    if normalize_unicode:
        out = unicodedata.normalize("NFKC", out)
    out = WHITESPACE_RE.sub(" ", out).strip()
    return out


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer applying entity-aware SMS normalization inside a Pipeline."""

    def __init__(
        self,
        unescape_html: bool = True,
        normalize_unicode: bool = True,
        replace_url: bool = True,
        replace_email: bool = True,
        replace_phone: bool = True,
        replace_money: bool = True,
        replace_numbers: bool = True,
        replace_placeholders: bool = True,
    ) -> None:
        self.unescape_html = unescape_html
        self.normalize_unicode = normalize_unicode
        self.replace_url = replace_url
        self.replace_email = replace_email
        self.replace_phone = replace_phone
        self.replace_money = replace_money
        self.replace_numbers = replace_numbers
        self.replace_placeholders = replace_placeholders

    def fit(self, X: Sequence[str], y: Any = None) -> TextPreprocessor:  # noqa: N803
        return self

    def transform_one(self, text: str) -> str:
        out = normalize_raw_text(
            text,
            unescape_html=self.unescape_html,
            normalize_unicode=self.normalize_unicode,
        )
        if self.replace_url:
            out = URL_RE.sub(" __URL__ ", out)
        if self.replace_email:
            out = EMAIL_RE.sub(" __EMAIL__ ", out)
        if self.replace_placeholders:
            out = PLACEHOLDER_RE.sub(" __PLACEHOLDER__ ", out)
        if self.replace_money:
            out = MONEY_RE.sub(" __MONEY__ ", out)
        if self.replace_phone:
            out = PHONE_RE.sub(" __PHONE__ ", out)
        if self.replace_numbers:
            out = NUMBER_RE.sub(" __NUM__ ", out)
        return WHITESPACE_RE.sub(" ", out).strip()

    def transform(self, X: Sequence[str]) -> list[str]:  # noqa: N803
        return [self.transform_one(item) for item in X]


def _is_fine_grained(source: str) -> bool:
    return source in FINE_GRAINED_SOURCES or source.startswith("incoming:")


def clean_dataset(
    df: pd.DataFrame,
    *,
    unescape_html: bool = True,
    normalize_unicode: bool = True,
    deduplicate: bool = True,
    conflict_strategy: str = "prefer_more_specific",
    min_chars: int = 2,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, normalize, deduplicate, and resolve label conflicts before splitting."""
    valid_labels = set(LABELS)
    n_input = int(len(df))

    work = df.copy()
    if "source" not in work.columns:
        work["source"] = "unknown"
    work["label"] = work["label"].fillna("").astype(str).str.strip().str.lower()
    work["text"] = [
        normalize_raw_text(
            t,
            unescape_html=unescape_html,
            normalize_unicode=normalize_unicode,
        )
        for t in work["text"].fillna("")
    ]

    invalid_label_mask = ~work["label"].isin(valid_labels)
    n_invalid_labels = int(invalid_label_mask.sum())
    work = work.loc[~invalid_label_mask].copy()

    short_mask = work["text"].str.len() < int(min_chars)
    n_short_or_empty = int(short_mask.sum())
    work = work.loc[~short_mask].copy()

    n_exact_duplicates_removed = 0
    n_cross_source_refined = 0
    n_conflicts_dropped = 0

    if deduplicate and len(work) > 0:
        work["_key"] = work["text"].str.lower()
        rows_to_keep: list[dict[str, str]] = []

        for _, group in work.groupby("_key", sort=False):
            unique_labels = set(group["label"].tolist())
            if len(unique_labels) == 1:
                # Prefer fine-grained source metadata when available
                ordered = group.sort_values(
                    by="source",
                    key=lambda s: s.map(lambda v: 0 if _is_fine_grained(str(v)) else 1),
                    kind="mergesort",
                )
                first = ordered.iloc[0]
                rows_to_keep.append(
                    {
                        "label": str(first["label"]),
                        "text": str(first["text"]),
                        "source": str(first["source"]),
                    }
                )
                n_exact_duplicates_removed += len(group) - 1
                continue

            # Label conflict detected across identical texts
            fine_rows = group.loc[group["source"].map(lambda s: _is_fine_grained(str(s)))]
            coarse_rows = group.loc[~group["source"].map(lambda s: _is_fine_grained(str(s)))]

            if (
                conflict_strategy == "prefer_more_specific"
                and len(fine_rows) > 0
                and len(coarse_rows) > 0
                and fine_rows["label"].nunique() == 1
                and coarse_rows["label"].isin({"spam"}).all()
                and fine_rows["label"].iloc[0] in {"spam", "smishing"}
            ):
                # Coarse 2-class UCI 'spam' refined by 3-class Mendeley/incoming 'smishing'
                first = fine_rows.iloc[0]
                rows_to_keep.append(
                    {
                        "label": str(first["label"]),
                        "text": str(first["text"]),
                        "source": str(first["source"]),
                    }
                )
                n_cross_source_refined += 1
                n_exact_duplicates_removed += len(group) - 1
            else:
                n_conflicts_dropped += len(group)

        cleaned = pd.DataFrame(rows_to_keep, columns=["label", "text", "source"])
    else:
        cleaned = work[["label", "text", "source"]].reset_index(drop=True)

    label_counts = {lbl: int((cleaned["label"] == lbl).sum()) for lbl in LABELS}
    source_counts = cleaned["source"].value_counts().to_dict() if len(cleaned) > 0 else {}
    report: dict[str, Any] = {
        "n_input_rows": n_input,
        "n_invalid_labels_dropped": n_invalid_labels,
        "n_short_or_empty_dropped": n_short_or_empty,
        "n_exact_duplicates_removed": int(n_exact_duplicates_removed),
        "n_cross_source_spam_to_smishing_refined": int(n_cross_source_refined),
        "n_label_conflict_rows_dropped": int(n_conflicts_dropped),
        "n_output_rows": int(len(cleaned)),
        "label_distribution": label_counts,
        "source_distribution": {str(k): int(v) for k, v in source_counts.items()},
    }
    return cleaned, report


def run_preprocess(
    cfg: Mapping[str, Any],
    base_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run full ingestion -> cleaning -> 3-way stratified split and persist artifacts."""
    combined_df, manifest = load_all_sources(cfg, base_dir=base_dir)
    prep_cfg = cfg.get("preprocess", {})

    cleaned_df, cleaning_report = clean_dataset(
        combined_df,
        unescape_html=bool(prep_cfg.get("unescape_html", True)),
        normalize_unicode=bool(prep_cfg.get("normalize_unicode", True)),
        deduplicate=bool(prep_cfg.get("deduplicate", True)),
        conflict_strategy=str(prep_cfg.get("conflict_strategy", "prefer_more_specific")),
        min_chars=int(prep_cfg.get("min_chars", 2)),
    )

    val_size = float(cfg.get("val_size", 0.15))
    test_size = float(cfg.get("test_size", 0.15))
    seed = int(cfg.get("seed", 42))
    train_df, val_df, test_df = split_train_val_test(
        cleaned_df, val_size=val_size, test_size=test_size, seed=seed
    )

    def _resolve(rel: str) -> Path:
        p = Path(rel)
        if p.is_absolute() or base_dir is None:
            return p
        return Path(base_dir) / p

    data_cfg = cfg.get("data", {})
    paths_cfg = cfg.get("paths", {})
    processed_dir = _resolve(str(data_cfg.get("processed_dir", "data/processed")))
    reports_dir = _resolve(str(paths_cfg.get("reports_dir", "reports")))
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(processed_dir / "train.csv", index=False, lineterminator="\n")
    val_df.to_csv(processed_dir / "val.csv", index=False, lineterminator="\n")
    test_df.to_csv(processed_dir / "test.csv", index=False, lineterminator="\n")

    full_report = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "split": {
            "val_size": val_size,
            "test_size": test_size,
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_test": int(len(test_df)),
            "train_labels": {lbl: int((train_df["label"] == lbl).sum()) for lbl in LABELS},
            "val_labels": {lbl: int((val_df["label"] == lbl).sum()) for lbl in LABELS},
            "test_labels": {lbl: int((test_df["label"] == lbl).sum()) for lbl in LABELS},
        },
        "data_manifest": manifest,
        "cleaning": cleaning_report,
    }
    (reports_dir / "cleaning_report.json").write_text(
        json.dumps(full_report, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "Preprocessed %d -> %d unique rows (train=%d, val=%d, test=%d)",
        cleaning_report["n_input_rows"],
        cleaning_report["n_output_rows"],
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return train_df, val_df, test_df, full_report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = OmegaConf.load(Path(__file__).resolve().parents[2] / "conf" / "config.yaml")
    _, _, _, rep = run_preprocess(cfg)
    print(json.dumps(rep["cleaning"], indent=2))
    print(json.dumps(rep["split"], indent=2))
