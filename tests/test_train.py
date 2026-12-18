import csv

from spam_detection.train import _append_history


def test_append_history_creates_file_with_lf_newlines(tmp_path):
    history_path = tmp_path / "metrics_history.csv"
    _append_history(history_path, {"timestamp": "2026-01-01T00:00:00+00:00", "f1": 0.94})

    raw = history_path.read_bytes()
    assert b"\r\n" not in raw
    with history_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["f1"] == "0.94"


def test_append_history_migrates_schema_then_appends_without_rewrite(tmp_path):
    history_path = tmp_path / "metrics_history.csv"
    _append_history(history_path, {"timestamp": "t1", "f1_spam": 0.94, "accuracy": 0.98})

    # Add a new column placed before `accuracy` in the dict order (simulates fd97801 migration)
    _append_history(
        history_path,
        {"timestamp": "t2", "f1_spam": 0.95, "roc_auc": 0.99, "accuracy": 0.99},
    )
    with history_path.open("r", newline="", encoding="utf-8") as f:
        header_after_migration = csv.DictReader(f).fieldnames
    assert header_after_migration == ["timestamp", "f1_spam", "accuracy", "roc_auc"]

    # Third call has identical column set in a different dict order: should append cleanly
    _append_history(
        history_path,
        {"timestamp": "t3", "f1_spam": 0.96, "roc_auc": 0.995, "accuracy": 0.991},
    )

    raw = history_path.read_bytes()
    assert b"\r\n" not in raw
    with history_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["timestamp", "f1_spam", "accuracy", "roc_auc"]
        rows = list(reader)

    assert len(rows) == 3
    assert rows[0] == {"timestamp": "t1", "f1_spam": "0.94", "accuracy": "0.98", "roc_auc": ""}
    assert rows[1] == {
        "timestamp": "t2",
        "f1_spam": "0.95",
        "accuracy": "0.99",
        "roc_auc": "0.99",
    }
    assert rows[2] == {
        "timestamp": "t3",
        "f1_spam": "0.96",
        "accuracy": "0.991",
        "roc_auc": "0.995",
    }
