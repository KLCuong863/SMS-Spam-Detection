import pytest

from spam_detection.data import split

EXPECTED_ROWS = 5574


def test_row_count(df):
    assert len(df) == EXPECTED_ROWS


def test_columns_and_labels(df):
    assert list(df.columns) == ["label", "text"]
    assert set(df["label"].unique()) == {"ham", "spam"}
    assert df["text"].str.len().gt(0).all()


def test_spam_ratio_is_about_13_percent(df):
    ratio = (df["label"] == "spam").mean()
    assert 0.12 < ratio < 0.15


def test_split_sizes_and_stratification(splits, df, cfg):
    train_df, test_df = splits
    assert len(train_df) + len(test_df) == len(df)
    assert len(test_df) == pytest.approx(len(df) * cfg.test_size, abs=1)
    train_ratio = (train_df["label"] == "spam").mean()
    test_ratio = (test_df["label"] == "spam").mean()
    assert abs(train_ratio - test_ratio) < 0.01


def test_split_is_reproducible(df, cfg):
    a_train, _ = split(df, cfg.test_size, cfg.seed)
    b_train, _ = split(df, cfg.test_size, cfg.seed)
    assert a_train.index.equals(b_train.index)
