"""Lightweight file-based model registry with atomic production pointer updates."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def registry_dir(models_dir: str | Path) -> Path:
    return Path(models_dir) / "registry"


def production_file(models_dir: str | Path) -> Path:
    return registry_dir(models_dir) / "production.json"


def get_production(models_dir: str | Path) -> dict[str, Any] | None:
    """Return the current production registry entry, or ``None`` if unset."""
    path = production_file(models_dir)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def atomic_copy_artifact(src: str | Path, dst: str | Path) -> Path:
    """Copy a model artifact atomically so readers never observe a partial file."""
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst_path.parent, suffix=".tmp")
    os.close(fd)
    try:
        shutil.copy2(src_path, tmp_name)
        os.replace(tmp_name, dst_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return dst_path


def set_production(
    models_dir: str | Path,
    run_id: str,
    model_name: str,
    candidate_path: str | Path,
    metrics: dict[str, Any],
    serve_file: str = "model.joblib",
) -> dict[str, Any]:
    """Atomically promote a candidate artifact to production and record history."""
    models_root = Path(models_dir)
    reg = registry_dir(models_root)
    reg.mkdir(parents=True, exist_ok=True)

    previous = get_production(models_root)
    serve_path = atomic_copy_artifact(candidate_path, models_root / serve_file)

    entry: dict[str, Any] = {
        "run_id": run_id,
        "model_name": model_name,
        "candidate_path": str(Path(candidate_path)),
        "serve_path": str(serve_path),
        "metrics": metrics,
        "promoted_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "previous_run_id": previous["run_id"] if previous else None,
    }
    _atomic_write_json(production_file(models_root), entry)

    with (reg / "history.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry
