"""Live scanner: predict the next move for every Nifty 500 stock, right now."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import data, features, universe
from .config import BUY_THRESHOLD, SELL_THRESHOLD, TIMEFRAMES, TZ, get_tf
from .model import load_model

log = logging.getLogger(__name__)


def signal_for(p: float) -> str:
    if p >= BUY_THRESHOLD:
        return "BUY"
    if p <= SELL_THRESHOLD:
        return "SELL"
    return "HOLD"


def predict_latest(raw: pd.DataFrame, interval: str, bundle: dict | None = None) -> pd.DataFrame:
    """Predict from the latest *closed* bar of each symbol in `raw`."""
    bundle = bundle or load_model(interval)
    feat = features.build(raw, interval, with_target=False)
    latest_ts = feat["timestamp"].max()
    last = feat.sort_values("timestamp").groupby("symbol").tail(1)
    # skip symbols with no fresh bar (halted / illiquid / delisted)
    last = last[last["timestamp"] == latest_ts].copy()
    p = bundle["model"].predict_proba(last[bundle["features"]])[:, 1]
    tf = get_tf(interval)
    out = pd.DataFrame({
        "symbol": last["symbol"].values,
        "bar_time": last["timestamp"].dt.tz_convert(TZ).reset_index(drop=True),
        "close": last["close"].round(2).values,
        "prob_up": np.round(p, 4),
        "signal": [signal_for(x) for x in p],
        "confidence": np.round(np.abs(p - 0.5) * 2, 4),
        "rsi": (last["rsi_14"] * 100).round(1).values,
        "chg_last_bar_%": (last["ret_1"] * 100).round(2).values,
        "vol_spike": np.round(np.exp(last["vol_ratio"].values), 2),
        # rough expected move = typical volatility over horizon, signed by view
        "exp_move_%": np.round((p - 0.5) * 2 * last["vol_20"].values * np.sqrt(tf.horizon) * 100, 2),
    })
    out["rank_pct"] = out["prob_up"].rank(pct=True).round(3)  # relative strength vs universe
    out["interval"] = interval
    out["horizon"] = tf.label
    # The 5m/15m models are trained on same-session moves only. In the last
    # `horizon` bars before 15:30 a prediction can't play out today.
    bar = pd.Timestamp(latest_ts).tz_convert(TZ)
    mins_left = 930 - (bar.hour * 60 + bar.minute + tf.minutes)
    out["late_session"] = bool(tf.same_session and mins_left < tf.horizon * tf.minutes)
    return out.sort_values("prob_up", ascending=False).reset_index(drop=True)


def scan(interval: str, source: str = "yahoo", symbols: list[str] | None = None,
         limit: int | None = None) -> pd.DataFrame:
    symbols = symbols or universe.symbols(limit=limit)
    raw = data.load(symbols, interval, source=source, live=True)
    if source != "synthetic":
        raw = data.drop_incomplete_bar(raw, interval)
    out = predict_latest(raw, interval)
    out["scanned_at"] = pd.Timestamp.now(tz=TZ).floor("s")
    return out


def consensus(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Combine timeframes: a stock bullish on 5m, 15m, 1h AND 1d is a stronger
    call than one bullish on a single timeframe."""
    wide = None
    for interval, df in results.items():
        col = df.set_index("symbol")["prob_up"].rename(interval)
        wide = col.to_frame() if wide is None else wide.join(col, how="outer")
    if wide is None:
        return pd.DataFrame()
    order = [i for i in TIMEFRAMES if i in wide.columns]
    wide = wide[order]
    edge = wide - 0.5
    wide["agree_up"] = (edge > 0).sum(axis=1)
    wide["agree_down"] = (edge < 0).sum(axis=1)
    wide["score"] = (edge.mean(axis=1) * 200).round(1)  # -100 .. +100
    wide["view"] = np.select([wide["score"] >= 8, wide["score"] <= -8], ["BULLISH", "BEARISH"], "NEUTRAL")
    return wide.sort_values("score", ascending=False).reset_index()
