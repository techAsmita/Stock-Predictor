"""End-to-end tests on synthetic data (no internet needed).  Run: pytest -q"""
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("NP_MODEL_DIR", tempfile.mkdtemp())
os.environ.setdefault("NP_LOG_DIR", tempfile.mkdtemp())

from nifty_predictor import data, features, model, scanner  # noqa: E402
from nifty_predictor.config import TZ  # noqa: E402

SYMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]


@pytest.mark.parametrize("interval", ["5m", "1h", "1d"])
def test_train_and_scan(interval):
    raw = data.synthetic(SYMS, interval, 1500, seed=1)
    feat = features.build(raw, interval)
    assert set(features.FEATURE_COLS).issubset(feat.columns)
    assert feat["target"].notna().sum() > 1000
    m = model.train(feat, interval, importance=False)
    assert 0.4 < m["accuracy"] < 1.0 and 0 < m["roc_auc"] < 1
    res = scanner.predict_latest(data.synthetic(SYMS, interval, 300, seed=2), interval)
    assert len(res) == len(SYMS)
    assert res["prob_up"].between(0, 1).all()
    assert set(res["signal"]) <= {"BUY", "SELL", "HOLD"}


def test_no_lookahead_in_features():
    """Features at time t must not change when future bars are appended."""
    raw = data.synthetic(SYMS, "15m", 600, seed=3)
    cut = raw["timestamp"].sort_values().unique()[400]
    a = features.build(raw[raw["timestamp"] <= cut], "15m", with_target=False)
    b = features.build(raw, "15m", with_target=False)
    a = a[a["timestamp"] == cut].set_index("symbol")[features.FEATURE_COLS]
    b = b[b["timestamp"] == cut].set_index("symbol")[features.FEATURE_COLS]
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


def test_intraday_target_stays_in_session():
    raw = data.synthetic(SYMS, "5m", 800, seed=4)
    feat = features.build(raw, "5m")
    late = feat[(feat["timestamp"].dt.hour == 15) & (feat["timestamp"].dt.minute >= 20)]
    assert late["target"].isna().all()


def test_time_split_has_purge_gap():
    raw = data.synthetic(SYMS, "1h", 800, seed=5)
    feat = features.build(raw, "1h")
    tr, te = model.time_split(feat, horizon=6)
    gap = sorted(feat["timestamp"].unique())
    assert gap.index(te["timestamp"].min()) - gap.index(tr["timestamp"].max()) > 6


def test_drop_incomplete_bar():
    ts = pd.date_range("2026-11-30 09:15", periods=4, freq="5min", tz=TZ)
    df = pd.DataFrame({"timestamp": ts, "close": 1.0})
    now = pd.Timestamp("2026-11-30 09:32", tz=TZ)  # 09:30 bar still forming
    assert data.drop_incomplete_bar(df, "5m", now)["timestamp"].max() == ts[2]


def test_yahoo_parsing(monkeypatch):
    """fetch_yahoo should reshape yfinance's wide MultiIndex output."""
    import yfinance as yf

    idx = pd.date_range("2026-11-27 09:15", periods=5, freq="5min", tz=TZ)

    def fake_download(tickers, **kw):
        cols = pd.MultiIndex.from_product([tickers, ["Open", "High", "Low", "Close", "Volume"]])
        return pd.DataFrame(np.random.rand(5, len(cols)) + 100, index=idx, columns=cols)

    monkeypatch.setattr(yf, "download", fake_download)
    out = data.fetch_yahoo(["RELIANCE", "TCS"], "5m", "5d")
    assert set(out["symbol"]) == {"RELIANCE", "TCS", data.INDEX_SYMBOL}
    assert list(out.columns[:2]) == ["timestamp", "open"]
