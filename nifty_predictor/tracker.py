"""Live track record: log every prediction, then grade it once the horizon passes.

Backtests can flatter a model; this is the honest check — what actually
happened after each live call.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data
from .config import LOG_DIR, get_tf

LOG = LOG_DIR / "predictions.csv"


def log_predictions(df: pd.DataFrame, source: str) -> None:
    cols = ["scanned_at", "interval", "symbol", "bar_time", "close", "prob_up", "signal"]
    out = df[cols].copy()
    out["source"] = source
    out.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)


def grade(source: str = "yahoo") -> pd.DataFrame:
    """Return graded predictions with realised direction where available."""
    if not LOG.exists():
        return pd.DataFrame()
    log = pd.read_csv(LOG)
    log = log[log["source"] == source].drop_duplicates(["interval", "symbol", "bar_time"])
    if log.empty:
        return log
    log["bar_time"] = pd.to_datetime(log["bar_time"], utc=True).dt.tz_convert("Asia/Kolkata")
    graded = []
    for interval, grp in log.groupby("interval"):
        tf = get_tf(interval)
        prices = data.load(sorted(grp["symbol"].unique()), interval, source=source, live=True)
        prices = prices.sort_values(["symbol", "timestamp"])
        for sym, g in grp.groupby("symbol"):
            ps = prices[prices["symbol"] == sym].reset_index(drop=True)
            if ps.empty:
                continue
            for _, row in g.iterrows():
                pos = ps.index[ps["timestamp"] == row["bar_time"]]
                if len(pos) == 0 or pos[0] + tf.horizon >= len(ps):
                    continue
                later = ps.loc[pos[0] + tf.horizon, "close"]
                r = dict(row)
                r["realised_ret_%"] = round((later / row["close"] - 1) * 100, 3)
                r["went_up"] = later > row["close"]
                r["correct"] = (row["prob_up"] > 0.5) == r["went_up"]
                graded.append(r)
    return pd.DataFrame(graded)


def summary(graded: pd.DataFrame) -> pd.DataFrame:
    if graded.empty:
        return graded
    g = graded.copy()
    g["is_signal"] = g["signal"] != "HOLD"
    rows = []
    for interval, d in g.groupby("interval"):
        s = d[d["is_signal"]]
        rows.append({
            "interval": interval, "graded": len(d), "accuracy_all": d["correct"].mean(),
            "signals": len(s), "accuracy_signals": s["correct"].mean() if len(s) else np.nan,
        })
    return pd.DataFrame(rows)
