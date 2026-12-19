"""Multi-source dataset ingestion, SHA-256 verification, and stratified splitting.

Supports:
- UCI SMS Spam Collection (2-class: ham, spam)
- Mendeley Balanced Spam & Smishing Dataset (3-class: ham, spam, smishing)
- Auto-discovered local drop-in datasets in ``data/incoming/`` (*.csv, *.tsv, *.jsonl)
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
from omegaconf import OmegaConf
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

DEFAULT_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DEFAULT_RAW_DIR = "data/raw"
DEFAULT_FILE_NAME = "SMSSpamCollection"

DEFAULT_MENDELEY_URL = (
    "https://data.mendeley.com/public-files/datasets/vmg875v4xs/files/"
    "f167b0a7-c411-45d4-9cbc-ee06c3b42753/file_downloaded"
)
DEFAULT_MENDELEY_FILE = "Dataset_10191.csv"
DEFAULT_MENDELEY_SHA256 = "68f464b4276d6c7e6967fccadb48e443cf3330dd529bd750ff237db98c33d08e"
DEFAULT_INCOMING_DIR = "data/incoming"


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    url: str = DEFAULT_URL,
    file_name: str = DEFAULT_FILE_NAME,
    force: bool = False,
) -> Path:
    """Download the zip archive from UCI and extract ``SMSSpamCollection``.

    Skips downloading if the target file already exists (unless ``force=True``).
    """
    raw_dir = Path(raw_dir)
    target = raw_dir / file_name
    if target.exists() and not force:
        logger.info("UCI data already exists at %s", target)
        return target

    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading UCI dataset from %s", url)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SMS-Spam-Detection/0.2"})
        with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310
            payload = resp.read()
    except Exception as exc:  # pragma: no cover - network failure
        raise RuntimeError(
            f"Cannot download UCI dataset from {url}: {exc}. "
            "Please download it manually from "
            "https://archive.ics.uci.edu/dataset/228/sms+spam+collection "
            f"and extract '{file_name}' into '{raw_dir}'."
        ) from exc

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        member = next((m for m in zf.namelist() if Path(m).name == file_name), None)
        if member is None:
            raise RuntimeError(f"'{file_name}' not found in archive: {zf.namelist()}")
        target.write_bytes(zf.read(member))

    logger.info("Saved UCI data to %s", target)
    return target


def download_mendeley(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    url: str = DEFAULT_MENDELEY_URL,
    file_name: str = DEFAULT_MENDELEY_FILE,
    expected_sha256: str | None = DEFAULT_MENDELEY_SHA256,
    force: bool = False,
) -> Path:
    """Download Mendeley ``Dataset_10191.csv`` and verify its SHA-256 hash when provided."""
    raw_dir = Path(raw_dir)
    target = raw_dir / file_name
    if target.exists() and not force:
        if expected_sha256 and sha256_file(target) != expected_sha256:
            logger.warning("Checksum mismatch on %s; re-downloading.", target)
        else:
            logger.info("Mendeley data already exists at %s", target)
            return target

    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading Mendeley dataset from %s", url)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "SMS-Spam-Detection/0.2"})
        with urllib.request.urlopen(req, timeout=90) as resp:  # noqa: S310
            payload = resp.read()
    except Exception as exc:  # pragma: no cover - network failure
        raise RuntimeError(
            f"Cannot download Mendeley dataset from {url}: {exc}. "
            "Download Dataset_10191.csv manually from "
            "https://data.mendeley.com/datasets/vmg875v4xs/1 "
            f"and place it into '{raw_dir}'."
        ) from exc

    if expected_sha256:
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {file_name}: expected {expected_sha256}, got {actual}"
            )

    target.write_bytes(payload)
    logger.info("Saved Mendeley data to %s (%d bytes)", target, len(payload))
    return target


def load_data(path: str | Path) -> pd.DataFrame:
    """Read the UCI tab-separated file into a DataFrame with columns ``label`` and ``text``."""
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        quoting=csv.QUOTE_NONE,
        encoding="utf-8",
        dtype=str,
    )
    df["label"] = df["label"].fillna("").str.strip().str.lower()
    df["text"] = df["text"].fillna("")
    return df


def _normalize_tabular_columns(df: pd.DataFrame, origin: str) -> pd.DataFrame:
    """Extract canonical ``label`` and ``text`` columns case-insensitively."""
    lower_map = {str(col).strip().lower(): col for col in df.columns}
    if "label" not in lower_map or "text" not in lower_map:
        raise ValueError(
            f"Dataset '{origin}' must contain 'label' and 'text' columns; got {list(df.columns)}"
        )
    out = pd.DataFrame(
        {
            "label": df[lower_map["label"]].fillna("").astype(str).str.strip().str.lower(),
            "text": df[lower_map["text"]].fillna("").astype(str),
        }
    )
    return out


def load_mendeley(path: str | Path) -> pd.DataFrame:
    """Read Mendeley ``Dataset_10191.csv`` into canonical ``(label, text)`` columns."""
    raw = pd.read_csv(path, encoding="utf-8", dtype=str)
    return _normalize_tabular_columns(raw, str(path))


def load_incoming_file(path: str | Path) -> pd.DataFrame:
    """Read a drop-in ``.csv``, ``.tsv``, or ``.jsonl`` file into ``(label, text)``."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        raw = pd.read_csv(file_path, encoding="utf-8", dtype=str)
        return _normalize_tabular_columns(raw, str(file_path))
    if suffix == ".tsv":
        raw = pd.read_csv(file_path, sep="\t", encoding="utf-8", dtype=str)
        return _normalize_tabular_columns(raw, str(file_path))
    if suffix == ".jsonl":
        records = [
            json.loads(line)
            for line in file_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not records:
            return pd.DataFrame(columns=["label", "text"])
        return _normalize_tabular_columns(pd.DataFrame(records), str(file_path))
    raise ValueError(f"Unsupported incoming file format: {file_path.name}")


def load_incoming(incoming_dir: str | Path = DEFAULT_INCOMING_DIR) -> tuple[pd.DataFrame, dict]:
    """Auto-discover and load all drop-in files under ``incoming_dir``."""
    inc_path = Path(incoming_dir)
    if not inc_path.exists():
        return pd.DataFrame(columns=["label", "text", "source"]), {}

    supported = {".csv", ".tsv", ".jsonl"}
    files = sorted(p for p in inc_path.iterdir() if p.is_file() and p.suffix.lower() in supported)
    frames: list[pd.DataFrame] = []
    manifest: dict[str, dict[str, Any]] = {}
    for fpath in files:
        df = load_incoming_file(fpath)
        source_name = f"incoming:{fpath.name}"
        df["source"] = source_name
        frames.append(df)
        manifest[source_name] = {
            "path": str(fpath),
            "rows": int(len(df)),
            "sha256": sha256_file(fpath),
        }
        logger.info("Loaded %d rows from incoming file %s", len(df), fpath.name)

    if not frames:
        return pd.DataFrame(columns=["label", "text", "source"]), {}
    return pd.concat(frames, ignore_index=True), manifest


def load_all_sources(
    cfg: Mapping[str, Any],
    base_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download/load all enabled data sources and return ``(combined_df, manifest)``."""
    data_cfg = cfg.get("data", {})
    sources_cfg = data_cfg.get("sources", {})

    def _resolve(rel: str) -> Path:
        p = Path(rel)
        if p.is_absolute() or base_dir is None:
            return p
        return Path(base_dir) / p

    raw_dir = _resolve(str(data_cfg.get("raw_dir", DEFAULT_RAW_DIR)))
    incoming_dir = _resolve(str(data_cfg.get("incoming_dir", DEFAULT_INCOMING_DIR)))

    frames: list[pd.DataFrame] = []
    files_manifest: dict[str, dict[str, Any]] = {}

    def _display_path(p: Path) -> str:
        if base_dir is not None:
            try:
                return p.relative_to(Path(base_dir)).as_posix()
            except ValueError:
                pass
        return p.as_posix()

    uci_cfg = sources_cfg.get("uci", {"enabled": True})
    if uci_cfg.get("enabled", True):
        uci_path = download(
            raw_dir=raw_dir,
            url=str(uci_cfg.get("url", DEFAULT_URL)),
            file_name=str(uci_cfg.get("file_name", DEFAULT_FILE_NAME)),
        )
        uci_df = load_data(uci_path)
        uci_df["source"] = "uci"
        frames.append(uci_df)
        files_manifest["uci"] = {
            "path": _display_path(uci_path),
            "rows": int(len(uci_df)),
            "sha256": sha256_file(uci_path),
        }

    mendeley_cfg = sources_cfg.get("mendeley", {"enabled": True})
    if mendeley_cfg.get("enabled", True):
        m_path = download_mendeley(
            raw_dir=raw_dir,
            url=str(mendeley_cfg.get("url", DEFAULT_MENDELEY_URL)),
            file_name=str(mendeley_cfg.get("file_name", DEFAULT_MENDELEY_FILE)),
            expected_sha256=mendeley_cfg.get("sha256", DEFAULT_MENDELEY_SHA256),
        )
        m_df = load_mendeley(m_path)
        m_df["source"] = "mendeley"
        frames.append(m_df)
        files_manifest["mendeley"] = {
            "path": _display_path(m_path),
            "rows": int(len(m_df)),
            "sha256": sha256_file(m_path),
        }

    inc_cfg = sources_cfg.get("incoming", {"enabled": True})
    if inc_cfg.get("enabled", True):
        inc_df, inc_manifest = load_incoming(incoming_dir)
        if len(inc_df) > 0:
            frames.append(inc_df)
            for k, v in inc_manifest.items():
                files_manifest[k] = {**v, "path": _display_path(Path(v["path"]))}

    if not frames:
        raise RuntimeError("No data sources enabled or loaded.")

    combined = pd.concat(frames, ignore_index=True)
    # Deterministic combined fingerprint across all active input files
    fp_hash = hashlib.sha256()
    for name in sorted(files_manifest):
        fp_hash.update(f"{name}:{files_manifest[name]['sha256']}\n".encode())

    manifest = {
        "fingerprint_sha256": fp_hash.hexdigest(),
        "total_raw_rows": int(len(combined)),
        "sources": files_manifest,
    }
    return combined, manifest


def split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 2-way train/test split returning ``(train_df, test_df)``."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )
    return train_df, test_df


def split_train_val_test(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 3-way split returning ``(train_df, val_df, test_df)``."""
    holdout_size = float(val_size) + float(test_size)
    if not (0.0 < holdout_size < 1.0):
        raise ValueError(f"val_size + test_size must be in (0, 1); got {holdout_size}")

    train_df, holdout_df = train_test_split(
        df,
        test_size=holdout_size,
        random_state=seed,
        stratify=df["label"],
    )
    rel_test = float(test_size) / holdout_size
    val_df, test_df = train_test_split(
        holdout_df,
        test_size=rel_test,
        random_state=seed,
        stratify=holdout_df["label"],
    )
    return train_df, val_df, test_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = OmegaConf.load(Path(__file__).resolve().parents[2] / "conf" / "config.yaml")
    combined, manifest = load_all_sources(cfg)
    print(f"Loaded {len(combined)} raw rows (fingerprint={manifest['fingerprint_sha256'][:12]})")
    for src_name, info in manifest["sources"].items():
        print(f"  - {src_name}: {info['rows']} rows (sha256={info['sha256'][:12]})")
    print(combined["label"].value_counts().to_string())
