"""Promotion gate: only promote a newly trained candidate if it beats production."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spam_detection.registry import get_production, set_production


def decide(
    candidate_score: float,
    production_score: float | None,
    min_delta: float = 0.0,
) -> tuple[bool, str]:
    """Compare candidate score against current production score."""
    if production_score is None:
        return True, "No production model yet -> promote candidate"
    delta = candidate_score - production_score
    if delta >= min_delta:
        return True, f"Candidate delta {delta:+.4f} >= min_delta {min_delta:.4f} -> promote"
    return False, (
        f"Candidate delta {delta:+.4f} < min_delta {min_delta:.4f} -> keep current production"
    )


def evaluate_and_promote(
    models_dir: str | Path,
    reports_dir: str | Path,
    run_id: str,
    model_name: str,
    candidate_path: str | Path,
    candidate_metrics: dict[str, Any],
    metric_name: str = "macro_f1",
    min_delta: float = 0.0,
    min_ham_specificity: float | None = None,
    serve_file: str = "model.joblib",
    force: bool = False,
) -> dict[str, Any]:
    """Gate promotion against the current production entry and log the decision."""
    if metric_name not in candidate_metrics or candidate_metrics[metric_name] is None:
        raise ValueError(f"Metric '{metric_name}' missing from candidate_metrics")

    candidate_score = float(candidate_metrics[metric_name])
    current_prod = get_production(models_dir)
    prod_score: float | None = None
    if current_prod is not None:
        raw_score = current_prod.get("metrics", {}).get(metric_name)
        if raw_score is not None:
            prod_score = float(raw_score)

    promoted, reason = decide(candidate_score, prod_score, min_delta=min_delta)

    # Secondary safety guardrail: never promote a model that degrades ham specificity below floor
    ham_spec = candidate_metrics.get("ham_specificity")
    if (
        promoted
        and min_ham_specificity is not None
        and ham_spec is not None
        and float(ham_spec) < float(min_ham_specificity)
    ):
        promoted = False
        reason = (
            f"Candidate ham_specificity {float(ham_spec):.4f} < "
            f"min_ham_specificity {float(min_ham_specificity):.4f} -> keep current production"
        )

    if force and not promoted:
        promoted = True
        reason = f"FORCE override: {reason}"

    if promoted:
        set_production(
            models_dir=models_dir,
            run_id=run_id,
            model_name=model_name,
            candidate_path=candidate_path,
            metrics=candidate_metrics,
            serve_file=serve_file,
        )

    decision = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_id": run_id,
        "model_name": model_name,
        "production_before": current_prod["run_id"] if current_prod else None,
        "metric": metric_name,
        "candidate_score": candidate_score,
        "production_score": prod_score,
        "min_delta": float(min_delta),
        "min_ham_specificity": (
            float(min_ham_specificity) if min_ham_specificity is not None else None
        ),
        "promoted": promoted,
        "reason": reason,
    }
    promo_dir = Path(reports_dir) / "promotions"
    promo_dir.mkdir(parents=True, exist_ok=True)
    (promo_dir / f"{run_id}.json").write_text(
        json.dumps(decision, indent=2) + "\n", encoding="utf-8"
    )
    return decision


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Promote a saved candidate artifact")
    parser.add_argument("--run-id", required=True, help="Candidate run_id under models/candidates/")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--metric", default="macro_f1")
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--min-ham-specificity", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    cand_dir = Path(args.models_dir) / "candidates"
    meta_path = cand_dir / f"{args.run_id}.json"
    model_path = cand_dir / f"{args.run_id}.joblib"
    if not meta_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            f"Candidate '{args.run_id}' not found in {cand_dir}. Train a candidate first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    decision = evaluate_and_promote(
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        run_id=args.run_id,
        model_name=meta["model_name"],
        candidate_path=model_path,
        candidate_metrics=meta["metrics"],
        metric_name=args.metric,
        min_delta=args.min_delta,
        min_ham_specificity=args.min_ham_specificity,
        force=args.force,
    )
    print(json.dumps(decision, indent=2))
    return decision


if __name__ == "__main__":
    main()
