"""Feature engineering: the model "reads the chart" so the user doesn't have to.

Everything a trader looks at on a candlestick chart — trend, momentum, RSI,
MACD, Bollinger Bands, candle shape, volume spikes, market direction — is
turned into scale-free numbers so one model can learn across all 500 stocks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEADZONE_K, RELATIVE_TARGET, get_tf
from .data import INDEX_SYMBOL

FEATURE_COLS = [
    # returns / momentum
    "ret_1", "ret_3", "ret_6", "ret_12", "ret_24",
    # trend
    "dist_sma10", "dist_sma20", "dist_sma50", "sma10_20", "ema12_26",
    # oscillators
    "rsi_14", "stoch_k", "macd_hist", "williams_r",
    # volatility
    "atr_pct", "vol_20", "bb_pctb", "bb_width", "range_pct",
    # candle shape
    "body_pct", "upper_wick", "lower_wick", "close_loc",
    # volume
    "vol_ratio", "obv_slope",
    # breakout
    "dist_high20", "dist_low20",
    # market context (Nifty 50) and cross-section
    "mkt_ret_1", "mkt_ret_6", "rel_ret_6", "xs_rank_1", "xs_rank_6",
    # time
    "tod", "dow",
]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / down.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def _single(df: pd.DataFrame) -> pd.DataFrame:
    """Indicators for one symbol (df sorted by timestamp)."""
    o, h, l, c, v = (df[k] for k in ["open", "high", "low", "close", "volume"])
    f = pd.DataFrame(index=df.index)
    logc = np.log(c)
    for n in (1, 3, 6, 12, 24):
        f[f"ret_{n}"] = logc.diff(n)

    sma10, sma20, sma50 = c.rolling(10).mean(), c.rolling(20).mean(), c.rolling(50).mean()
    f["dist_sma10"] = c / sma10 - 1
    f["dist_sma20"] = c / sma20 - 1
    f["dist_sma50"] = c / sma50 - 1
    f["sma10_20"] = sma10 / sma20 - 1
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    f["ema12_26"] = ema12 / ema26 - 1
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c

    f["rsi_14"] = _rsi(c) / 100
    low14, high14 = l.rolling(14).min(), h.rolling(14).max()
    rng14 = (high14 - low14).replace(0, np.nan)
    f["stoch_k"] = (c - low14) / rng14
    f["williams_r"] = (high14 - c) / rng14

    prev_c = c.shift()
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.rolling(14).mean() / c
    f["vol_20"] = f["ret_1"].rolling(20).std()
    std20 = c.rolling(20).std()
    f["bb_pctb"] = (c - (sma20 - 2 * std20)) / (4 * std20).replace(0, np.nan)
    f["bb_width"] = 4 * std20 / sma20
    f["range_pct"] = (h - l) / c

    rng_ = (h - l).replace(0, np.nan)
    f["body_pct"] = (c - o) / rng_
    f["upper_wick"] = (h - np.maximum(o, c)) / rng_
    f["lower_wick"] = (np.minimum(o, c) - l) / rng_
    f["close_loc"] = (c - l) / rng_

    f["vol_ratio"] = np.log1p(v) - np.log1p(v.rolling(20).mean())
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    f["obv_slope"] = obv.diff(10) / v.rolling(10).sum().replace(0, np.nan)

    f["dist_high20"] = c / h.rolling(20).max() - 1
    f["dist_low20"] = c / l.rolling(20).min() - 1
    return f


def build(df: pd.DataFrame, interval: str, with_target: bool = True) -> pd.DataFrame:
    """Turn long OHLCV into a feature matrix (+ optional training target)."""
    tf = get_tf(interval)
    df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)

    parts = []
    for _, g in df.groupby("symbol", sort=False):
        parts.append(_single(g))
    feats = pd.concat(parts).loc[df.index]
    out = pd.concat([df, feats], axis=1)

    # Market context from the Nifty 50 index
    idx = out[out["symbol"] == INDEX_SYMBOL][["timestamp", "ret_1", "ret_6"]]
    idx = idx.rename(columns={"ret_1": "mkt_ret_1", "ret_6": "mkt_ret_6"})
    out = out[out["symbol"] != INDEX_SYMBOL].merge(idx, on="timestamp", how="left")
    out[["mkt_ret_1", "mkt_ret_6"]] = out[["mkt_ret_1", "mkt_ret_6"]].fillna(0.0)
    out["rel_ret_6"] = out["ret_6"] - out["mkt_ret_6"]

    # Cross-sectional rank: how is this stock doing vs the other 499 right now?
    grp = out.groupby("timestamp")
    out["xs_rank_1"] = grp["ret_1"].rank(pct=True)
    out["xs_rank_6"] = grp["ret_6"].rank(pct=True)

    ts = out["timestamp"]
    out["tod"] = (ts.dt.hour * 60 + ts.dt.minute - 555) / 375 if tf.intraday else 0.0
    out["dow"] = ts.dt.day_of_week / 4

    out = out.replace([np.inf, -np.inf], np.nan)

    if with_target:
        out = add_target(out, interval)
    return out.sort_values(["timestamp", "symbol"]).reset_index(drop=True)


def add_target(out: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Label = did the stock close higher `horizon` bars later?

    Moves smaller than DEADZONE_K x expected volatility are labelled NaN and
    excluded from training — they're noise, not signal. For intraday frames,
    targets that cross into the next session (overnight gap) are excluded too.
    """
    tf = get_tf(interval)
    h = tf.horizon
    out = out.sort_values(["symbol", "timestamp"]).copy()
    g = out.groupby("symbol", sort=False)
    fut_close = g["close"].shift(-h)
    out["fwd_ret"] = np.log(fut_close / out["close"])
    if tf.same_session:
        same_day = g["timestamp"].shift(-h).dt.date == out["timestamp"].dt.date
        out.loc[~same_day.fillna(False).astype(bool), "fwd_ret"] = np.nan
    if RELATIVE_TARGET:
        out["fwd_ret"] = out["fwd_ret"] - out.groupby("timestamp")["fwd_ret"].transform("median")
    expected = out["vol_20"] * np.sqrt(h)
    out["target"] = (out["fwd_ret"] > 0).astype(float)
    small = out["fwd_ret"].abs() < DEADZONE_K * expected
    out.loc[small | out["fwd_ret"].isna(), "target"] = np.nan
    return out
