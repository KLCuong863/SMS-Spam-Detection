"""Download, load and split the UCI SMS Spam Collection dataset."""

from __future__ import annotations

import csv
import io
import logging
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

DEFAULT_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DEFAULT_RAW_DIR = "data/raw"
DEFAULT_FILE_NAME = "SMSSpamCollection"


def download_data(
    url: str = DEFAULT_URL,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    file_name: str = DEFAULT_FILE_NAME,
    force: bool = False,
) -> Path:
    """Download the zip archive from UCI and extract the data file.

    Returns the path of the extracted ``SMSSpamCollection`` file. Skips the
    download if the file already exists (unless ``force=True``).
    """
    raw_dir = Path(raw_dir)
    target = raw_dir / file_name
    if target.exists() and not force:
        logger.info("Data already exists at %s", target)
        return target

    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310
            payload = resp.read()
    except Exception as exc:  # pragma: no cover - network failure
        raise RuntimeError(
            f"Cannot download dataset from {url}: {exc}. "
            "Please download it manually from "
            "https://archive.ics.uci.edu/dataset/228/sms+spam+collection "
            f"and extract '{file_name}' into '{raw_dir}'."
        ) from exc

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        member = next((m for m in zf.namelist() if Path(m).name == file_name), None)
        if member is None:
            raise RuntimeError(f"'{file_name}' not found in archive: {zf.namelist()}")
        target.write_bytes(zf.read(member))

    logger.info("Saved data to %s", target)
    return target


def load_data(path: str | Path) -> pd.DataFrame:
    """Read the tab-separated file into a DataFrame with columns ``label`` and ``text``."""
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        quoting=csv.QUOTE_NONE,
        encoding="utf-8",
        dtype=str,
    )
    df["label"] = df["label"].str.strip()
    df["text"] = df["text"].fillna("")
    return df


def split_data(
    df: pd.DataFrame, test_size: float, random_state: int
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Stratified train/test split. Returns ``X_train, X_test, y_train, y_test``."""
    return train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    path = download_data()
    data = load_data(path)
    print(f"Loaded {len(data)} rows from {path}")
    print(data["label"].value_counts(normalize=True).round(4).to_string())
