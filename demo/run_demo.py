"""One-command presentation demo runner for SMS Spam & Smishing Detection API.

Usage:
    python demo/run_demo.py
    python demo/run_demo.py --url http://localhost:8000
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_CSV_PATH = Path(__file__).resolve().parent / "demo_test.csv"
DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "requests.jsonl"


def _http_json(url: str, payload: dict | None = None, timeout: int = 15) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        return json.loads(resp.read().decode("utf-8"))


def _load_demo_rows(csv_path: Path) -> list[tuple[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return [(row["label"].strip(), row["text"].strip()) for row in reader]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run live presentation demo against SMS API.")
    parser.add_argument("--url", default=DEFAULT_API_URL, help="Base URL of running FastAPI server")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV_PATH, help="Path to demo CSV file")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")

    # 1. Check /model
    try:
        info = _http_json(f"{base_url}/model")
    except urllib.error.URLError as exc:
        print(f"[ERROR] Khong ket noi duoc API tai {base_url}: {exc.reason}")
        print("Hay khoi dong API truoc:")
        print("  docker compose up -d")
        print("  hoac: uvicorn spam_detection.api:app --host 0.0.0.0 --port 8000")
        return 1

    print("=" * 84)
    print("SMS SPAM & SMISHING DETECTION (3-CLASS) - LIVE PRESENTATION DEMO")
    print("=" * 84)
    print(
        f"Model: {info.get('model_name')} | Threshold: {info.get('threshold')} | "
        f"Labels: {info.get('labels')}"
    )
    if info.get("data_fingerprint"):
        print(f"Data SHA-256: {info['data_fingerprint'][:16]}...")

    # 2. Load unseen demo test set & call /predict/batch
    rows = _load_demo_rows(args.csv)
    texts = [text for _, text in rows]
    result = _http_json(f"{base_url}/predict/batch", payload={"texts": texts})
    preds = result["predictions"]

    print("-" * 84)
    print(f"{'#':>2}  {'TRUE':8}  {'PRED':8}  {'OK':4}  {'THREAT':>6}  SMS TEXT")
    print("-" * 84)

    correct = 0
    per_class_total: dict[str, int] = {}
    per_class_ok: dict[str, int] = {}
    smishing_to_ham = 0

    for idx, ((true_lbl, text), item) in enumerate(zip(rows, preds, strict=True), start=1):
        pred_lbl = item["label"]
        is_ok = true_lbl == pred_lbl
        correct += int(is_ok)
        per_class_total[true_lbl] = per_class_total.get(true_lbl, 0) + 1
        per_class_ok[true_lbl] = per_class_ok.get(true_lbl, 0) + int(is_ok)
        if true_lbl == "smishing" and pred_lbl == "ham":
            smishing_to_ham += 1

        snippet = text if len(text) <= 44 else f"{text[:41]}..."
        status = "PASS" if is_ok else "FAIL"
        print(
            f"{idx:2d}  {true_lbl:8}  {pred_lbl:8}  {status:4}  "
            f"{item['threat_probability']:6.3f}  {snippet}"
        )

    # 3. Print summary
    total = len(rows)
    acc = (correct / total * 100.0) if total else 0.0
    print("=" * 84)
    print(
        f"SUMMARY: {correct}/{total} ({acc:.1f}%) | "
        f"Batch Latency: {result['latency_ms']} ms | "
        f"Smishing -> Ham leaks: {smishing_to_ham}"
    )
    class_parts = [
        f"{lbl}: {per_class_ok.get(lbl, 0)}/{per_class_total.get(lbl, 0)}"
        for lbl in ("ham", "spam", "smishing")
    ]
    print("Per-class:", " | ".join(class_parts))

    # 4. Privacy log check (if local logs/requests.jsonl exists)
    if DEFAULT_LOG_PATH.exists():
        lines = DEFAULT_LOG_PATH.read_text(encoding="utf-8").splitlines()
        if lines:
            print("-" * 84)
            print("Latest anonymous log (0% raw SMS):")
            print(" ", lines[-1])
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
