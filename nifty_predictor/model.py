"""Training and evaluation.

One gradient-boosted model per timeframe, pooled across all Nifty 500 stocks.
Pooling gives ~500x more training examples than a per-stock model and the
scale-free features make stocks comparable.

Evaluation is strictly out-of-time: the last 20% of timestamps are held out,
with a purge gap of `horizon` bars so no training label overlaps the test set.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, roc_auc_score

from .config import BUY_THRESHOLD, MODEL_DIR, RANDOM_STATE, SELL_THRESHOLD, TEST_FRACTION, get_tf
from .features import FEATURE_COLS

log = logging.getLogger(__name__)


def make_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.03, max_iter=300, max_leaf_nodes=15, min_samples_leaf=500,
        l2_regularization=5.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, random_state=RANDOM_STATE,
    )


def time_split(feat: pd.DataFrame, horizon: int, test_fraction: float = TEST_FRACTION):
    stamps = np.sort(feat["timestamp"].unique())
    cut = int(len(stamps) * (1 - test_fraction))
    train_end, test_start = stamps[cut - 1], stamps[min(cut + horizon, len(stamps) - 1)]
    train = feat[feat["timestamp"] <= train_end]
    test = feat[feat["timestamp"] >= test_start]
    return train, test


def evaluate(model, test: pd.DataFrame) -> dict:
    labelled = test.dropna(subset=["target"])
    p = model.predict_proba(labelled[FEATURE_COLS])[:, 1]
    y = labelled["target"].values
    m = {
        "test_samples": int(len(labelled)),
        "accuracy": float(accuracy_score(y, p > 0.5)),
        "baseline_accuracy": float(max(y.mean(), 1 - y.mean())),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan"),
    }
    conf = (p >= BUY_THRESHOLD) | (p <= SELL_THRESHOLD)
    m["signal_coverage"] = float(conf.mean())
    m["signal_accuracy"] = float(accuracy_score(y[conf], p[conf] > 0.5)) if conf.any() else float("nan")

    # Trading view on ALL test bars (including small moves): avg forward return
    allbars = test.dropna(subset=["fwd_ret"]).copy()
    allbars["p"] = model.predict_proba(allbars[FEATURE_COLS])[:, 1]
    buy = allbars.loc[allbars["p"] >= BUY_THRESHOLD, "fwd_ret"]
    sell = allbars.loc[allbars["p"] <= SELL_THRESHOLD, "fwd_ret"]
    m["avg_fwd_ret_buy_bps"] = float(buy.mean() * 1e4) if len(buy) else float("nan")
    m["avg_fwd_ret_sell_bps"] = float(sell.mean() * 1e4) if len(sell) else float("nan")
    m["avg_fwd_ret_all_bps"] = float(allbars["fwd_ret"].mean() * 1e4)

    # Cross-sectional: at each timestamp, top-10 vs bottom-10 stocks by P(up)
    k = 10
    ranked = allbars.sort_values(["timestamp", "p"])
    grp = ranked.groupby("timestamp")["fwd_ret"]
    top = grp.apply(lambda s: s.tail(k).mean())
    bot = grp.apply(lambda s: s.head(k).mean())
    spread = (top - bot).dropna()
    m["top10_minus_bottom10_bps"] = float(spread.mean() * 1e4) if len(spread) else float("nan")
    m["top10_hit_rate"] = float((spread > 0).mean()) if len(spread) else float("nan")
    return m


def train(feat: pd.DataFrame, interval: str, importance: bool = True) -> dict:
    tf = get_tf(interval)
    train_df, test_df = time_split(feat, tf.horizon)
    tr = train_df.dropna(subset=["target"])
    if len(tr) < 1000:
        raise ValueError(f"Only {len(tr)} training rows for {interval}; need more history/symbols.")
    log.info("[%s] training on %d rows, testing on %d bars", interval, len(tr), len(test_df))

    model = make_model()
    model.fit(tr[FEATURE_COLS], tr["target"])
    metrics = evaluate(model, test_df)
    metrics.update({
        "interval": interval, "horizon_bars": tf.horizon, "horizon": tf.label,
        "train_samples": int(len(tr)), "symbols": int(feat["symbol"].nunique()),
        "train_period": [str(train_df["timestamp"].min()), str(train_df["timestamp"].max())],
        "test_period": [str(test_df["timestamp"].min()), str(test_df["timestamp"].max())],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    })

    if importance:
        sample = test_df.dropna(subset=["target"])
        sample = sample.sample(min(20000, len(sample)), random_state=RANDOM_STATE)
        pi = permutation_importance(model, sample[FEATURE_COLS], sample["target"], n_repeats=3,
                                    random_state=RANDOM_STATE, scoring="roc_auc", n_jobs=-1)
        metrics["feature_importance"] = dict(sorted(
            zip(FEATURE_COLS, map(float, pi.importances_mean)), key=lambda kv: -kv[1]))

    # Refit on all labelled data (train + test) for live use
    full = feat.dropna(subset=["target"])
    final = make_model().fit(full[FEATURE_COLS], full["target"])
    joblib.dump({"model": final, "features": FEATURE_COLS, "interval": interval,
                 "metrics": metrics}, model_path(interval))
    (MODEL_DIR / f"metrics_{interval}.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def model_path(interval: str):
    return MODEL_DIR / f"model_{interval}.joblib"


def load_model(interval: str) -> dict:
    path = model_path(interval)
    if not path.exists():
        raise FileNotFoundError(f"No model for {interval}. Run: python -m nifty_predictor train --interval {interval}")
    return joblib.load(path)


def load_metrics(interval: str) -> dict | None:
    path = MODEL_DIR / f"metrics_{interval}.json"
    return json.loads(path.read_text()) if path.exists() else None
