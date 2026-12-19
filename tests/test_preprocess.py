import json

import joblib
import pandas as pd

from spam_detection.model import build_pipeline
from spam_detection.preprocess import TextPreprocessor, clean_dataset, run_preprocess


def test_text_preprocessor_entity_normalization():
    prep = TextPreprocessor()
    raw = (
        "URGENT &amp; FREE! Claim £500 &lt;#&gt; at http://phish.test "
        "or email a@b.com or call 09061701461 in 24h"
    )
    out = prep.transform_one(raw)
    assert "&amp;" not in out
    assert "&lt;" not in out
    assert "__URL__" in out
    assert "__EMAIL__" in out
    assert "__MONEY__" in out
    assert "__PHONE__" in out
    assert "__PLACEHOLDER__" in out


def test_clean_dataset_deduplicates_and_resolves_conflicts():
    df = pd.DataFrame(
        [
            # Exact duplicate within same label
            {"label": "ham", "text": "Hey &amp; see you soon", "source": "uci"},
            {"label": "ham", "text": "Hey & see you soon  ", "source": "mendeley"},
            # Cross-source refinement: UCI 'spam' refined by Mendeley 'smishing' -> keep smishing
            {"label": "spam", "text": "Call 09061701461 to claim prize", "source": "uci"},
            {"label": "smishing", "text": "call 09061701461 to claim prize", "source": "mendeley"},
            # Genuine intra-source conflict -> must be dropped
            {"label": "spam", "text": "Ambiguous duplicate message", "source": "mendeley"},
            {"label": "smishing", "text": "Ambiguous duplicate message", "source": "mendeley"},
            # Invalid label and too-short text -> dropped
            {"label": "unknown", "text": "Invalid label row", "source": "uci"},
            {"label": "ham", "text": " ", "source": "uci"},
        ]
    )
    cleaned, report = clean_dataset(df)
    assert report["n_input_rows"] == 8
    assert report["n_invalid_labels_dropped"] == 1
    assert report["n_short_or_empty_dropped"] == 1
    assert report["n_cross_source_spam_to_smishing_refined"] == 1
    assert report["n_label_conflict_rows_dropped"] == 2
    assert report["n_output_rows"] == 2

    by_text = dict(zip(cleaned["text"].str.lower(), cleaned["label"], strict=True))
    assert by_text["hey & see you soon"] == "ham"
    assert by_text["call 09061701461 to claim prize"] == "smishing"


def test_pipeline_with_preprocessor_survives_joblib_roundtrip(small_df, cfg, tmp_path):
    pipe = build_pipeline("logreg", cfg).fit(small_df["text"], small_df["label"])
    out_file = tmp_path / "pipe.joblib"
    joblib.dump(pipe, out_file)
    reloaded = joblib.load(out_file)
    preds = reloaded.predict(["URGENT verify at http://bad.example call 09061701461"])
    assert preds[0] in {"ham", "spam", "smishing"}


def test_run_preprocess_end_to_end_with_incoming_drop(small_df, tmp_path):
    raw_dir = tmp_path / "data" / "raw"
    inc_dir = tmp_path / "data" / "incoming"
    raw_dir.mkdir(parents=True)
    inc_dir.mkdir(parents=True)

    # Create mock Mendeley CSV from small_df + one incoming CSV
    m_df = pd.DataFrame(
        {
            "LABEL": small_df["label"].str.capitalize(),
            "TEXT": small_df["text"],
            "URL": "No",
            "EMAIL": "No",
            "PHONE": "No",
        }
    )
    m_df.to_csv(raw_dir / "Dataset_10191.csv", index=False)
    (inc_dir / "extra.csv").write_text(
        "label,text\n"
        "smishing,Extra phishing link http://evil.test\n"
        "spam,Extra promotional offer win cash\n"
        "ham,Extra casual friendly greeting today\n",
        encoding="utf-8",
    )

    test_cfg = {
        "seed": 42,
        "val_size": 0.15,
        "test_size": 0.15,
        "data": {
            "raw_dir": "data/raw",
            "processed_dir": "data/processed",
            "incoming_dir": "data/incoming",
            "sources": {
                "uci": {"enabled": False},
                "mendeley": {"enabled": True, "file_name": "Dataset_10191.csv", "sha256": None},
                "incoming": {"enabled": True},
            },
        },
        "preprocess": {"deduplicate": True},
        "paths": {"reports_dir": "reports"},
    }
    train_df, val_df, test_df, report = run_preprocess(test_cfg, base_dir=tmp_path)
    assert len(train_df) + len(val_df) + len(test_df) == len(small_df) + 3
    assert "incoming:extra.csv" in report["data_manifest"]["sources"]
    assert (tmp_path / "data" / "processed" / "train.csv").exists()
    assert (tmp_path / "data" / "processed" / "val.csv").exists()
    assert (tmp_path / "data" / "processed" / "test.csv").exists()

    saved_rep = json.loads((tmp_path / "reports" / "cleaning_report.json").read_text("utf-8"))
    assert saved_rep["cleaning"]["n_output_rows"] == len(small_df) + 3
