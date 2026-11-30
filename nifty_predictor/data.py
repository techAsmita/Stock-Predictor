"""Market data loading.

All data is returned in *long* format: one row per (symbol, timestamp) with
columns symbol, timestamp, open, high, low, close, volume. The Nifty 50 index
is included under the symbol ``INDEX`` and is used for market-context features.

Sources
-------
yahoo      Live/historical NSE prices via yfinance (free, ~15 min delay on some
           feeds). Swap in a broker API (Zerodha Kite, Upstox) via
           ``fetch_broker`` for true tick-level live data.
synthetic  Realistic random-walk data with weak, learnable structure. Used for
           the offline demo and tests so the pipeline runs without internet.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .config import DATA_DIR, INDEX_TICKER, MARKET_CLOSE, MARKET_OPEN, NSE_SUFFIX, TZ, get_tf

log = logging.getLogger(__name__)
OHLCV = ["open", "high", "low", "close", "volume"]
INDEX_SYMBOL = "INDEX"


# --------------------------------------------------------------------------- #
# Yahoo Finance
# --------------------------------------------------------------------------- #
def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _to_long(frame: pd.DataFrame, symbol: str) -> pd.DataFrame | None:
    frame = frame.dropna(how="all")
    if frame.empty:
        return None
    frame = frame.rename(columns=str.lower)
    if not set(OHLCV).issubset(frame.columns):
        return None
    out = frame[OHLCV].copy()
    idx = pd.DatetimeIndex(out.index)
    idx = idx.tz_localize(TZ) if idx.tz is None else idx.tz_convert(TZ)
    out.index = idx
    out = out.dropna(subset=["close"])
    out["symbol"] = symbol
    out.index.name = "timestamp"
    return out.reset_index()


def fetch_yahoo(symbols: list[str], interval: str, period: str,
                batch_size: int = 50) -> pd.DataFrame:
    import yfinance as yf

    tickers = [s + NSE_SUFFIX for s in symbols] + [INDEX_TICKER]
    parts = []
    for batch in _chunks(tickers, batch_size):
        df = yf.download(batch, interval=interval, period=period, group_by="ticker",
                         auto_adjust=True, threads=True, progress=False)
        if df is None or df.empty:
            continue
        for t in batch:
            try:
                sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
            except KeyError:
                continue
            sym = INDEX_SYMBOL if t == INDEX_TICKER else t[: -len(NSE_SUFFIX)]
            long = _to_long(sub, sym)
            if long is not None:
                parts.append(long)
    if not parts:
        raise RuntimeError("Yahoo returned no data (network blocked or market symbols invalid).")
    out = pd.concat(parts, ignore_index=True)
    got = out["symbol"].nunique() - 1
    log.info("Fetched %s bars for %d/%d symbols", interval, got, len(symbols))
    return out.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def fetch_broker(symbols: list[str], interval: str, period: str) -> pd.DataFrame:
    """Hook for a real-time broker feed (Zerodha Kite Connect / Upstox).

    Implement with the broker's historical-candles endpoint and return the same
    long format as ``fetch_yahoo``. Kept as a stub because it needs API keys.
    """
    raise NotImplementedError("Plug in Kite Connect / Upstox API credentials here.")


# --------------------------------------------------------------------------- #
# Synthetic data
# --------------------------------------------------------------------------- #
def _session_timestamps(interval: str, n_bars: int, end: datetime | None = None) -> pd.DatetimeIndex:
    tf = get_tf(interval)
    end = pd.Timestamp(end or datetime.now()).tz_localize(None).normalize()
    if not tf.intraday:
        days = pd.bdate_range(end=end, periods=n_bars)
        return days.tz_localize(TZ) + pd.Timedelta(hours=MARKET_OPEN[0], minutes=MARKET_OPEN[1])
    open_min = MARKET_OPEN[0] * 60 + MARKET_OPEN[1]
    close_min = MARKET_CLOSE[0] * 60 + MARKET_CLOSE[1]
    per_day = int(np.ceil((close_min - open_min) / tf.minutes))  # 1h -> 7 bars like NSE
    n_days = int(np.ceil(n_bars / per_day)) + 1
    days = pd.bdate_range(end=end - timedelta(days=1), periods=n_days)
    stamps = [d + pd.Timedelta(minutes=open_min + i * tf.minutes) for d in days for i in range(per_day)]
    return pd.DatetimeIndex(stamps[-n_bars:]).tz_localize(TZ)


def synthetic(symbols: list[str], interval: str, n_bars: int = 1500, seed: int = 7,
              end: datetime | None = None) -> pd.DataFrame:
    """Random-walk OHLCV with a market factor, short-term momentum and
    mean-reversion to a moving average — enough structure for a model to find,
    like real markets, but far from deterministic."""
    rng = np.random.default_rng(seed)
    ts = _session_timestamps(interval, n_bars, end)
    n = len(ts)
    scale = np.sqrt(get_tf(interval).minutes / 375) * 0.015  # daily vol ~1.5%
    market = rng.standard_t(5, n) * scale * 0.6
    frames = []
    for i, sym in enumerate([INDEX_SYMBOL] + list(symbols)):
        beta = 1.0 if sym == INDEX_SYMBOL else rng.uniform(0.6, 1.4)
        idio_scale = 0.0 if sym == INDEX_SYMBOL else scale * rng.uniform(0.6, 1.2)
        price = np.empty(n)
        rets = np.empty(n)
        p, ma, prev = rng.uniform(100, 3000), None, 0.0
        for t in range(n):
            ma = p if ma is None else 0.95 * ma + 0.05 * p
            drift = 0.05 * prev - 0.04 * np.log(p / ma)  # momentum + mean reversion
            r = beta * market[t] + drift + rng.standard_t(4) * idio_scale
            p *= np.exp(r)
            price[t], rets[t], prev = p, r, r
        spread = np.abs(rng.normal(0, scale * 0.6, n)) * price
        open_ = np.concatenate([[price[0]], price[:-1]]) * np.exp(rng.normal(0, scale * 0.15, n))
        high = np.maximum(open_, price) + spread * rng.uniform(0.2, 1, n)
        low = np.minimum(open_, price) - spread * rng.uniform(0.2, 1, n)
        vol = (rng.lognormal(12, 0.5, n) * (1 + 30 * np.abs(rets))).astype("int64")
        frames.append(pd.DataFrame({"symbol": sym, "timestamp": ts, "open": open_, "high": high,
                                    "low": low, "close": price, "volume": vol}))
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load(symbols: list[str], interval: str, source: str = "yahoo", live: bool = False,
         n_bars: int | None = None) -> pd.DataFrame:
    tf = get_tf(interval)
    period = tf.live_period if live else tf.history_period
    if source == "yahoo":
        return fetch_yahoo(symbols, interval, period)
    if source == "broker":
        return fetch_broker(symbols, interval, period)
    if source == "synthetic":
        default = 400 if live else {"5m": 3000, "15m": 2000, "1h": 2500, "1d": 2500}[interval]
        # live demo: a fresh random path each minute so the dashboard "moves"
        seed = int(pd.Timestamp.now().timestamp() // 60) if live else 7
        df = synthetic(symbols, interval, n_bars or default, seed=seed)
        if live and tf.same_session:  # pretend "now" is mid-session
            last_day = df["timestamp"].max().normalize()
            cutoff = last_day + pd.Timedelta(minutes=555 + (seed % 300))
            df = df[df["timestamp"] <= cutoff]
        return df
    raise ValueError(f"Unknown source {source!r}")


def cache_path(interval: str, source: str):
    return DATA_DIR / f"{source}_{interval}.pkl"


def save(df: pd.DataFrame, interval: str, source: str) -> None:
    df.to_pickle(cache_path(interval, source))


def load_cached(interval: str, source: str) -> pd.DataFrame:
    path = cache_path(interval, source)
    if not path.exists():
        raise FileNotFoundError(f"No cached data at {path}. Run: python -m nifty_predictor download --interval {interval}")
    return pd.read_pickle(path)


def drop_incomplete_bar(df: pd.DataFrame, interval: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """During market hours the latest bar is still forming; predicting from it
    would use data that will change. Remove bars that haven't closed yet."""
    tf = get_tf(interval)
    now = now or pd.Timestamp.now(tz=TZ)
    if not tf.intraday:
        # today's daily candle is still forming until the 15:30 close
        close_today = now.normalize() + pd.Timedelta(hours=MARKET_CLOSE[0], minutes=MARKET_CLOSE[1])
        if now < close_today:
            return df[df["timestamp"].dt.tz_convert(TZ).dt.normalize() < now.normalize()]
        return df
    closes_at = df["timestamp"] + pd.Timedelta(minutes=tf.minutes)
    return df[closes_at <= now]
