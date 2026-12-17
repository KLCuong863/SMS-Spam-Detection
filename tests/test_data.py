import pytest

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
    X_train, X_test, y_train, y_test = splits
    assert len(X_train) + len(X_test) == len(df)
    assert len(X_test) == pytest.approx(len(df) * cfg.data.test_size, abs=1)
    train_ratio = (y_train == "spam").mean()
    test_ratio = (y_test == "spam").mean()
    assert abs(train_ratio - test_ratio) < 0.01


def test_split_is_reproducible(df, cfg):
    from spam_detection.data import split_data

    a = split_data(df, cfg.data.test_size, cfg.seed)
    b = split_data(df, cfg.data.test_size, cfg.seed)
    assert a[0].index.equals(b[0].index)
