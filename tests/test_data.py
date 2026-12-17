from pathlib import Path

import pytest

from spam_detection.data import load_data, split

ROOT = Path(__file__).resolve().parents[1]
REAL_DATA_PATH = ROOT / "data" / "raw" / "SMSSpamCollection"
EXPECTED_ROWS = 5574


@pytest.mark.slow
def test_load_real_data():
    if not REAL_DATA_PATH.exists():
        pytest.skip(f"Real dataset not found at {REAL_DATA_PATH}")
    df = load_data(REAL_DATA_PATH)
    assert len(df) == EXPECTED_ROWS
    assert list(df.columns) == ["label", "text"]
    assert set(df["label"].unique()) == {"ham", "spam"}


def test_labels_only_ham_or_spam(small_df):
    assert list(small_df.columns) == ["label", "text"]
    assert set(small_df["label"].unique()) <= {"ham", "spam"}
    assert small_df["text"].str.len().gt(0).all()


def test_split_preserves_rows_and_stratification(small_df, cfg):
    train_df, test_df = split(small_df, test_size=cfg.test_size, seed=cfg.seed)
    assert len(train_df) + len(test_df) == len(small_df)
    assert len(test_df) == pytest.approx(len(small_df) * cfg.test_size, abs=1)

    train_spam_ratio = (train_df["label"] == "spam").mean()
    test_spam_ratio = (test_df["label"] == "spam").mean()
    assert abs(train_spam_ratio - test_spam_ratio) < 0.05


def test_split_is_reproducible(small_df, cfg):
    train_a, test_a = split(small_df, test_size=cfg.test_size, seed=cfg.seed)
    train_b, test_b = split(small_df, test_size=cfg.test_size, seed=cfg.seed)
    assert train_a.index.equals(train_b.index)
    assert test_a.index.equals(test_b.index)
