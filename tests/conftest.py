from pathlib import Path

import pytest
from omegaconf import OmegaConf

from spam_detection.data import download, load_data, split

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def cfg():
    return OmegaConf.load(ROOT / "conf" / "config.yaml")


@pytest.fixture(scope="session")
def df(cfg):
    path = download(ROOT / cfg.data.raw_dir, cfg.data.url, cfg.data.file_name)
    return load_data(path)


@pytest.fixture(scope="session")
def splits(df, cfg):
    return split(df, cfg.test_size, cfg.seed)
