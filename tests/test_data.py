import json
from pathlib import Path

import pytest

from spam_detection import LABELS
from spam_detection.data import (
    load_data,
    load_incoming,
    load_mendeley,
    split,
    split_train_val_test,
)

ROOT = Path(__file__).resolve().parents[1]
UCI_PATH = ROOT / "data" / "raw" / "SMSSpamCollection"
MENDELEY_PATH = ROOT / "data" / "raw" / "Dataset_10191.csv"


@pytest.mark.slow
def test_load_real_uci_data():
    if not UCI_PATH.exists():
        pytest.skip(f"Real UCI dataset not found at {UCI_PATH}")
    df = load_data(UCI_PATH)
    assert len(df) == 5574
    assert list(df.columns) == ["label", "text"]
    assert set(df["label"].unique()) == {"ham", "spam"}


@pytest.mark.slow
def test_load_real_mendeley_data():
    if not MENDELEY_PATH.exists():
        pytest.skip(f"Real Mendeley dataset not found at {MENDELEY_PATH}")
    df = load_mendeley(MENDELEY_PATH)
    assert len(df) == 10191
    assert list(df.columns) == ["label", "text"]
    assert set(df["label"].unique()) == set(LABELS)


def test_labels_only_valid_classes(small_df):
    assert list(small_df.columns) == ["label", "text"]
    assert set(small_df["label"].unique()) == set(LABELS)
    assert small_df["text"].str.len().gt(0).all()


def test_split_train_val_test_preserves_rows_and_stratification(small_df, cfg):
    train_df, val_df, test_df = split_train_val_test(
        small_df, val_size=cfg.val_size, test_size=cfg.test_size, seed=cfg.seed
    )
    assert len(train_df) + len(val_df) + len(test_df) == len(small_df)
    assert len(val_df) == pytest.approx(len(small_df) * cfg.val_size, abs=2)
    assert len(test_df) == pytest.approx(len(small_df) * cfg.test_size, abs=2)

    # Disjoint indices
    assert set(train_df.index).isdisjoint(set(val_df.index))
    assert set(train_df.index).isdisjoint(set(test_df.index))
    assert set(val_df.index).isdisjoint(set(test_df.index))

    for lbl in LABELS:
        tr = (train_df["label"] == lbl).mean()
        va = (val_df["label"] == lbl).mean()
        te = (test_df["label"] == lbl).mean()
        assert abs(tr - va) < 0.08
        assert abs(tr - te) < 0.08


def test_split_train_val_test_is_reproducible(small_df, cfg):
    a = split_train_val_test(small_df, val_size=cfg.val_size, test_size=cfg.test_size, seed=42)
    b = split_train_val_test(small_df, val_size=cfg.val_size, test_size=cfg.test_size, seed=42)
    for part_a, part_b in zip(a, b, strict=True):
        assert part_a.index.equals(part_b.index)


def test_legacy_two_way_split_still_works(small_df):
    train_df, test_df = split(small_df, test_size=0.2, seed=42)
    assert len(train_df) + len(test_df) == len(small_df)


def test_load_mendeley_and_incoming_auto_discovery(tmp_path):
    mendeley_csv = tmp_path / "Dataset_10191.csv"
    mendeley_csv.write_text(
        "LABEL,TEXT,URL,EMAIL,PHONE\n"
        "Ham,See you at noon,No,No,No\n"
        "Smishing,Verify bank at http://bad.example,Yes,No,No\n",
        encoding="utf-8",
    )
    m_df = load_mendeley(mendeley_csv)
    assert list(m_df["label"]) == ["ham", "smishing"]

    inc_dir = tmp_path / "incoming"
    inc_dir.mkdir()
    (inc_dir / "batch1.csv").write_text(
        "label,text\nspam,Free gift voucher reply WIN\n",
        encoding="utf-8",
    )
    (inc_dir / "batch2.jsonl").write_text(
        json.dumps({"LABEL": "Smishing", "TEXT": "Click http://phish.test now"}) + "\n",
        encoding="utf-8",
    )
    inc_df, manifest = load_incoming(inc_dir)
    assert len(inc_df) == 2
    assert set(inc_df["label"]) == {"spam", "smishing"}
    assert set(manifest) == {"incoming:batch1.csv", "incoming:batch2.jsonl"}
