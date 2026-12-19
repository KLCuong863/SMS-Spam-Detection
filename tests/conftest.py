from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from spam_detection.model import build_pipeline

ROOT = Path(__file__).resolve().parents[1]

_SPAM_TEMPLATES = [
    "WINNER! Claim your free cash prize of £500 now, reply WIN to 85069",
    "FREE entry to win a brand new mobile phone! Exclusive promo offer today",
    "Congratulations! Reply YES for a free holiday voucher and gift bonus",
    "Special loyalty sale: 50% discount on ringtones & games, text START",
    "Exclusive free shopping voucher! Claim your guaranteed reward right now",
]

_SMISHING_TEMPLATES = [
    "URGENT: Your bank account is suspended. Verify immediately at http://secure-bank-check.com",
    "Security alert! Call 09061701461 immediately to unlock your debit card PIN",
    "IRS tax refund pending. Confirm your SSN and password at http://bit.ly/tax-claim",
    "Delivery failed! Pay £2.99 customs fee via http://track-parcel-alert.net or call 08712101358",
    "Account locked due to unusual login. Send verification code to support@fake-verify.org",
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
]


@pytest.fixture(scope="session")
def cfg():
    return OmegaConf.load(ROOT / "conf" / "config.yaml")


@pytest.fixture(scope="session")
def small_df() -> pd.DataFrame:
    """Synthetic 120-row 3-class dataset (60 ham, 30 spam, 30 smishing)."""
    rows = []
    for idx in range(60):
        rows.append(
            {"label": "ham", "text": f"{_HAM_TEMPLATES[idx % len(_HAM_TEMPLATES)]} ({idx})"}
        )
    for idx in range(30):
        rows.append(
            {"label": "spam", "text": f"{_SPAM_TEMPLATES[idx % len(_SPAM_TEMPLATES)]} ({idx})"}
        )
    for idx in range(30):
        rows.append(
            {
                "label": "smishing",
                "text": f"{_SMISHING_TEMPLATES[idx % len(_SMISHING_TEMPLATES)]} ({idx})",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def trained_pipeline(small_df, cfg):
    """3-class Logistic Regression pipeline fit on ``small_df``."""
    return build_pipeline("logreg", cfg).fit(small_df["text"], small_df["label"])
