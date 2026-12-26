"""Watch ``data/incoming/`` for new labeled datasets and trigger safe retraining.

Follows the project's MLOps safety invariant: data/label drift alone is a warning
and never triggers blind pseudo-label retraining. Automated retraining runs ONLY
when new or updated labeled files (*.csv, *.tsv, *.jsonl) appear under
``data/incoming/``, passes through the multi-criteria Promotion Gate, updates
``reports/reference_features.csv``, and optionally calls ``POST /reload`` on the
running FastAPI service.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spam_detection.data import DEFAULT_INCOMING_DIR, sha256_file

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".jsonl"}
DEFAULT_STATE_PATH = "reports/.incoming_watch_state.json"


def incoming_fingerprint(
    incoming_dir: str | Path = DEFAULT_INCOMING_DIR,
) -> tuple[str | None, list[str]]:
    """Return deterministic SHA-256 over all supported drop-in files, or ``(None, [])``."""
    inc_path = Path(incoming_dir)
    if not inc_path.exists():
        return None, []
    files = sorted(
        p for p in inc_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        return None, []

    digest = hashlib.sha256()
    names: list[str] = []
    for fpath in files:
        digest.update(f"{fpath.name}:{sha256_file(fpath)}\n".encode())
        names.append(fpath.name)
    return digest.hexdigest(), names


def _read_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_state_atomic(state_path: Path, payload: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=state_path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        os.replace(tmp_name, state_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _default_train_runner(reload_api_url: str | None = None) -> int:
    """Invoke ``python -m spam_detection.train`` safely without shell interpolation."""
    cmd = [sys.executable, "-m", "spam_detection.train"]
    if reload_api_url:
        cmd.append(f"train.reload_api_url={reload_api_url}")
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def check_and_retrain_once(
    incoming_dir: str | Path = DEFAULT_INCOMING_DIR,
    state_path: str | Path = DEFAULT_STATE_PATH,
    *,
    reload_api_url: str | None = None,
    runner: Callable[[str | None], int] | None = None,
) -> dict[str, Any]:
    """Check ``incoming_dir`` once and trigger retraining if new/updated files exist."""
    fp, files = incoming_fingerprint(incoming_dir)
    now_iso = datetime.now(UTC).isoformat(timespec="seconds")
    if fp is None:
        return {
            "timestamp": now_iso,
            "action": "idle",
            "reason": "no_incoming_files",
            "files": [],
        }

    state_file = Path(state_path)
    prev = _read_state(state_file)
    if prev.get("last_fingerprint") == fp:
        return {
            "timestamp": now_iso,
            "action": "skipped",
            "reason": "already_processed",
            "fingerprint": fp,
            "files": files,
        }

    exec_fn = runner or _default_train_runner
    logger.info("Detected new incoming dataset(s) %s; launching retrain pipeline...", files)
    exit_code = int(exec_fn(reload_api_url))
    result: dict[str, Any] = {
        "timestamp": now_iso,
        "action": "retrained" if exit_code == 0 else "failed",
        "exit_code": exit_code,
        "fingerprint": fp,
        "files": files,
    }
    if exit_code == 0:
        _write_state_atomic(
            state_file,
            {
                "last_fingerprint": fp,
                "files": files,
                "processed_at": now_iso,
            },
        )
    return result


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Watch data/incoming/ for new labeled SMS files and trigger safe retraining"
    )
    parser.add_argument("--incoming-dir", default=DEFAULT_INCOMING_DIR)
    parser.add_argument("--state-file", default=DEFAULT_STATE_PATH)
    parser.add_argument(
        "--reload-url",
        default=os.environ.get("RELOAD_API_URL"),
        help="Optional FastAPI base URL (e.g. http://localhost:8001) for POST /reload",
    )
    parser.add_argument("--interval", type=float, default=60.0)
    parser.add_argument("--once", action="store_true", help="Run a single check and exit")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.once:
        res = check_and_retrain_once(
            incoming_dir=args.incoming_dir,
            state_path=args.state_file,
            reload_api_url=args.reload_url,
        )
        print(json.dumps(res, indent=2))
        return res

    logger.info(
        "Watching %s every %.1fs (reload_url=%s)",
        args.incoming_dir,
        args.interval,
        args.reload_url or "disabled",
    )
    last_res: dict[str, Any] = {}
    try:
        while True:
            last_res = check_and_retrain_once(
                incoming_dir=args.incoming_dir,
                state_path=args.state_file,
                reload_api_url=args.reload_url,
            )
            if last_res.get("action") in {"retrained", "failed"}:
                logger.info("Watcher cycle result: %s", last_res)
            time.sleep(max(args.interval, 1.0))
    except KeyboardInterrupt:
        logger.info("Retrain watcher stopped.")
    return last_res


if __name__ == "__main__":
    main()
