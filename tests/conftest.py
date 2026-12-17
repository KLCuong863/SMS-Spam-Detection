from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from spam_detection.model import build_pipeline

ROOT = Path(__file__).resolve().parents[1]

_SPAM_TEMPLATES = [
    "WINNER! Claim your free cash prize now by calling 09061701461",
    "URGENT! You won a free holiday voucher. Call now to claim your prize",
    "FREE entry to win a brand new phone! Call now for your free prize",
    "Congratulations! Reply WIN now for a free gift voucher and cash prize",
    "Exclusive free offer! Claim your guaranteed cash prize, call now",
]

_HAM_TEMPLATES = [
    "Hey, are we still meeting for lunch at noon today?",
    "I will be home in twenty minutes, need anything from the store?",
    "Can you send me the meeting notes when you get a chance?",
    "Thanks for helping with the assignment earlier today.",
    "Let us catch up tomorrow morning after the lecture.",
    "Did you finish reading the chapter for next week?",
    "Running five minutes late, traffic is a bit heavy.",
    "Happy birthday! Hope you have a wonderful day ahead.",
    "I left the umbrella near the front door for you.",
    "Call me when you arrive at the station.",
    "Sure, that time works well for me, see you then.",
    "Remember to bring your charger before leaving the office.",
    "Just finished dinner, going for a quick walk now.",
    "No worries at all, we can reschedule to Friday afternoon.",
    "Good morning! Have a safe trip back home.",
    "Are you joining the study group at the library tonight?",
    "Please let me know once the package arrives safely.",
]


@pytest.fixture(scope="session")
def cfg():
    return OmegaConf.load(ROOT / "conf" / "config.yaml")


@pytest.fixture(scope="session")
def small_df() -> pd.DataFrame:
    """Synthetic 100-row dataset (~15% spam), independent of the UCI file."""
    rows = []
    for idx in range(85):
        text = f"{_HAM_TEMPLATES[idx % len(_HAM_TEMPLATES)]} ({idx})"
        rows.append({"label": "ham", "text": text})
    for idx in range(15):
        text = f"{_SPAM_TEMPLATES[idx % len(_SPAM_TEMPLATES)]} ({idx})"
        rows.append({"label": "spam", "text": text})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def trained_pipeline(small_df, cfg):
    """Logistic Regression pipeline fit on ``small_df``."""
    return build_pipeline("logreg", cfg).fit(small_df["text"], small_df["label"])
