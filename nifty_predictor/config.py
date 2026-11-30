"""Central configuration for every timeframe the system supports."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("NP_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("NP_MODEL_DIR", ROOT / "models"))
LOG_DIR = Path(os.getenv("NP_LOG_DIR", ROOT / "logs"))
for _d in (DATA_DIR, MODEL_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TZ = "Asia/Kolkata"
MARKET_OPEN = (9, 15)
MARKET_CLOSE = (15, 30)
INDEX_TICKER = "^NSEI"  # Nifty 50, used as market context
NSE_SUFFIX = ".NS"

# Default data source: "yahoo" (live) or "synthetic" (offline demo / tests)
DEFAULT_SOURCE = os.getenv("NP_SOURCE", "yahoo")


@dataclass(frozen=True)
class Timeframe:
    interval: str          # yfinance interval string
    minutes: int           # bar length in minutes (1d = 375 trading minutes)
    history_period: str    # how much history to pull for training (Yahoo limits)
    live_period: str       # how much history to pull for a live scan
    horizon: int           # predict direction over the next `horizon` bars
    intraday: bool
    same_session: bool     # targets must not cross the overnight gap
    label: str             # human-readable horizon

    @property
    def horizon_text(self) -> str:
        return self.label


TIMEFRAMES: dict[str, Timeframe] = {
    # Yahoo serves at most 60 days of 5m/15m bars and ~730 days of 1h bars.
    "5m": Timeframe("5m", 5, "60d", "5d", 3, True, True, "next 15 min"),
    "15m": Timeframe("15m", 15, "60d", "10d", 4, True, True, "next 1 hour"),
    "1h": Timeframe("1h", 60, "730d", "90d", 6, True, False, "next ~1 session"),
    "1d": Timeframe("1d", 375, "10y", "2y", 5, False, False, "next 5 sessions"),
}

# Signal thresholds on P(up)
BUY_THRESHOLD = float(os.getenv("NP_BUY", 0.55))
SELL_THRESHOLD = float(os.getenv("NP_SELL", 0.45))

# Training: drop samples whose forward move is tiny relative to volatility
# (they are coin flips and only add label noise).
DEADZONE_K = 0.2
# Predict whether a stock beats the average Nifty 500 stock (relative) instead of
# raw up/down. Removes market-regime noise, which dominates short histories.
RELATIVE_TARGET = os.getenv("NP_RELATIVE", "1") == "1"
TEST_FRACTION = 0.2
RANDOM_STATE = 42


def get_tf(interval: str) -> Timeframe:
    if interval not in TIMEFRAMES:
        raise ValueError(f"Unknown interval {interval!r}. Use one of {list(TIMEFRAMES)}")
    return TIMEFRAMES[interval]
