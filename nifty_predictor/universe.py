"""The Nifty 500 stock universe.

The official constituent list is published by NSE as a CSV and changes during
index rebalancing, so we download it at runtime and cache it. If NSE can't be
reached, a bundled fallback of large, liquid Nifty 500 names is used.
"""
from __future__ import annotations

import io
import logging

import pandas as pd

from .config import DATA_DIR

log = logging.getLogger(__name__)

NSE_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
CACHE = DATA_DIR / "nifty500_constituents.csv"

FALLBACK = """RELIANCE,TCS,HDFCBANK,ICICIBANK,INFY,BHARTIARTL,ITC,SBIN,LT,HINDUNILVR,
KOTAKBANK,AXISBANK,BAJFINANCE,MARUTI,ASIANPAINT,HCLTECH,SUNPHARMA,TITAN,ULTRACEMCO,
WIPRO,NESTLEIND,ONGC,NTPC,POWERGRID,M&M,TATASTEEL,JSWSTEEL,ADANIENT,ADANIPORTS,
COALINDIA,BAJAJFINSV,TECHM,HINDALCO,GRASIM,DRREDDY,CIPLA,EICHERMOT,HEROMOTOCO,
BRITANNIA,DIVISLAB,APOLLOHOSP,TATACONSUM,BPCL,INDUSINDBK,SBILIFE,HDFCLIFE,
SHRIRAMFIN,BAJAJ-AUTO,TRENT,BEL,HAL,DLF,PIDILITIND,SIEMENS,GODREJCP,DABUR,HAVELLS,
VEDL,IOC,GAIL,TATAPOWER,BANKBARODA,PNB,CANBK,CHOLAFIN,AMBUJACEM,SHREECEM,
BERGEPAINT,COLPAL,MARICO,LUPIN,AUROPHARMA,BIOCON,TORNTPHARM,MUTHOOTFIN,PAGEIND,
BOSCHLTD,ICICIGI,ICICIPRULI,NAUKRI,INDIGO,IRCTC,ZYDUSLIFE,MOTHERSON,ASHOKLEY,
TVSMOTOR,BHEL,SAIL,NMDC,JINDALSTEL,TATACOMM,PERSISTENT,MPHASIS,LTIM,COFORGE,
POLYCAB,ABB,CUMMINSIND,VOLTAS,MRF,BALKRISIND,UPL,PIIND,SRF,DEEPAKNTR,FEDERALBNK,
IDFCFIRSTB,AUBANK,LICHSGFIN,RECLTD,PFC,IRFC,CONCOR,PETRONET,OBEROIRLTY,GODREJPROP,
JUBLFOOD,INDHOTEL"""


def fallback_symbols() -> list[str]:
    return [s.strip() for s in FALLBACK.replace("\n", "").split(",") if s.strip()]


def _download_nse() -> pd.DataFrame:
    import requests

    headers = {"User-Agent": "Mozilla/5.0 (nifty500-predictor)"}
    r = requests.get(NSE_URL, headers=headers, timeout=15)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = [c.strip() for c in df.columns]
    return df


def load_universe(refresh: bool = False, limit: int | None = None) -> pd.DataFrame:
    """Return a DataFrame with at least `symbol` and `industry` columns."""
    df = None
    if CACHE.exists() and not refresh:
        df = pd.read_csv(CACHE)
    else:
        try:
            raw = _download_nse()
            df = pd.DataFrame({
                "symbol": raw["Symbol"].astype(str).str.strip(),
                "company": raw.get("Company Name", raw["Symbol"]),
                "industry": raw.get("Industry", "Unknown"),
            })
            df.to_csv(CACHE, index=False)
            log.info("Downloaded %d Nifty 500 constituents from NSE", len(df))
        except Exception as exc:  # network blocked, NSE down, format change
            log.warning("NSE list unavailable (%s); using bundled fallback", exc)
    if df is None:
        syms = fallback_symbols()
        df = pd.DataFrame({"symbol": syms, "company": syms, "industry": "Unknown"})
    if limit:
        df = df.head(limit)
    return df.reset_index(drop=True)


def symbols(limit: int | None = None, refresh: bool = False) -> list[str]:
    return load_universe(refresh=refresh, limit=limit)["symbol"].tolist()
