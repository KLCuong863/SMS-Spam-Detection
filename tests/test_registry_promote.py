import json

import joblib
import pytest

from spam_detection.promote import decide, evaluate_and_promote
from spam_detection.registry import get_production, production_file, set_production


def test_decide_logic():
    ok, _ = decide(0.90, None, min_delta=0.01)
    assert ok is True

    ok, _ = decide(0.95, 0.94, min_delta=0.01)
    assert ok is True

    ok, _ = decide(0.945, 0.94, min_delta=0.01)
    assert ok is False


def test_registry_atomic_set_and_history(tmp_path):
    models_dir = tmp_path / "models"
    cand1 = models_dir / "candidates" / "run_1.joblib"
    cand1.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model_name": "logreg", "version": 1}, cand1)

    assert get_production(models_dir) is None
    entry1 = set_production(models_dir, "run_1", "logreg", cand1, {"f1_spam": 0.94})
    assert entry1["run_id"] == "run_1"
    assert entry1["previous_run_id"] is None
    assert production_file(models_dir).exists()
    assert joblib.load(models_dir / "model.joblib")["version"] == 1

    cand2 = models_dir / "candidates" / "run_2.joblib"
    joblib.dump({"model_name": "naive_bayes", "version": 2}, cand2)
    entry2 = set_production(models_dir, "run_2", "naive_bayes", cand2, {"f1_spam": 0.95})
    assert entry2["previous_run_id"] == "run_1"
    assert joblib.load(models_dir / "model.joblib")["version"] == 2

    history = (models_dir / "registry" / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history) == 2
    assert json.loads(history[1])["run_id"] == "run_2"


def test_promotion_gate_blocks_regression_and_supports_force(tmp_path):
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    cand_dir = models_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    c1 = cand_dir / "v1.joblib"
    c2 = cand_dir / "v2.joblib"
    c3 = cand_dir / "v3.joblib"
    joblib.dump({"tag": "v1"}, c1)
    joblib.dump({"tag": "v2"}, c2)
    joblib.dump({"tag": "v3"}, c3)

    d1 = evaluate_and_promote(
        models_dir, reports_dir, "v1", "logreg", c1, {"f1_spam": 0.9437}, min_delta=0.0
    )
    assert d1["promoted"] is True
    assert joblib.load(models_dir / "model.joblib")["tag"] == "v1"

    # Worse candidate must be rejected and production model preserved
    d2 = evaluate_and_promote(
        models_dir, reports_dir, "v2", "logreg", c2, {"f1_spam": 0.9004}, min_delta=0.0
    )
    assert d2["promoted"] is False
    assert get_production(models_dir)["run_id"] == "v1"
    assert joblib.load(models_dir / "model.joblib")["tag"] == "v1"

    # Force override promotes even when score is lower
    d3 = evaluate_and_promote(
        models_dir,
        reports_dir,
        "v3",
        "naive_bayes",
        c3,
        {"f1_spam": 0.91},
        min_delta=0.0,
        force=True,
    )
    assert d3["promoted"] is True
    assert get_production(models_dir)["run_id"] == "v3"
    assert joblib.load(models_dir / "model.joblib")["tag"] == "v3"
    assert (reports_dir / "promotions" / "v3.json").exists()


def test_promotion_gate_missing_metric_raises(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        evaluate_and_promote(
            tmp_path / "models",
            tmp_path / "reports",
            "v1",
            "logreg",
            tmp_path / "x.joblib",
            {"accuracy": 0.9},
            metric_name="f1_spam",
        )
