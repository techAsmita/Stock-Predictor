"""Command line interface.

    python -m nifty_predictor download --interval all
    python -m nifty_predictor train    --interval all
    python -m nifty_predictor scan     --interval 15m --top 15
    python -m nifty_predictor scan     --interval all          # multi-timeframe consensus
    python -m nifty_predictor track                            # grade past live calls
    python -m nifty_predictor demo                             # offline, synthetic data
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from . import data, features, model, scanner, tracker, universe
from .config import DEFAULT_SOURCE, TIMEFRAMES

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def _intervals(arg: str) -> list[str]:
    return list(TIMEFRAMES) if arg == "all" else [i.strip() for i in arg.split(",")]


def cmd_download(a):
    syms = universe.symbols(limit=a.limit, refresh=a.refresh)
    for iv in _intervals(a.interval):
        df = data.load(syms, iv, source=a.source)
        data.save(df, iv, a.source)
        print(f"[{iv}] saved {len(df):,} bars for {df['symbol'].nunique() - 1} stocks")


def cmd_train(a):
    for iv in _intervals(a.interval):
        raw = data.load_cached(iv, a.source)
        feat = features.build(raw, iv)
        m = model.train(feat, iv, importance=not a.fast)
        _print_metrics(m)


def _print_metrics(m: dict):
    print(f"\n=== {m['interval']} model  (predicts {m['horizon']}) ===")
    print(f"  stocks: {m['symbols']}   train rows: {m['train_samples']:,}   test rows: {m['test_samples']:,}")
    print(f"  accuracy {m['accuracy']:.3f}  vs baseline {m['baseline_accuracy']:.3f}   AUC {m['roc_auc']:.3f}")
    print(f"  BUY/SELL signals: {m['signal_coverage']:.0%} of bars, accuracy {m['signal_accuracy']:.3f}")
    print(f"  avg next-move after BUY {m['avg_fwd_ret_buy_bps']:+.1f} bps | after SELL {m['avg_fwd_ret_sell_bps']:+.1f} bps")
    print(f"  top-10 minus bottom-10 spread {m['top10_minus_bottom10_bps']:+.1f} bps per bar "
          f"(positive {m['top10_hit_rate']:.0%} of the time)")
    if "feature_importance" in m:
        top = list(m["feature_importance"].items())[:6]
        print("  top drivers: " + ", ".join(f"{k}" for k, _ in top))


def cmd_scan(a):
    results = {}
    for iv in _intervals(a.interval):
        res = scanner.scan(iv, source=a.source, limit=a.limit)
        tracker.log_predictions(res, a.source)
        results[iv] = res
        print(f"\n=== {iv}: {res['horizon'].iat[0]}  (bar {res['bar_time'].iat[0]}) ===")
        cols = ["symbol", "close", "prob_up", "signal", "confidence", "rsi", "exp_move_%"]
        print("Top BUY candidates:\n", res.head(a.top)[cols].to_string(index=False))
        print("Top SELL candidates:\n", res.tail(a.top).iloc[::-1][cols].to_string(index=False))
    if len(results) > 1:
        print("\n=== Multi-timeframe consensus ===")
        print(scanner.consensus(results).head(a.top).to_string(index=False))


def cmd_track(a):
    graded = tracker.grade(a.source)
    if graded.empty:
        print("Nothing to grade yet — run `scan` and wait for the horizon to pass.")
        return
    print(tracker.summary(graded).to_string(index=False))


def cmd_demo(a):
    """Full pipeline on synthetic data: no internet needed."""
    a.source = "synthetic"
    a.refresh = False
    a.limit = a.limit or 80
    a.interval = "all"
    a.fast = True
    cmd_download(a)
    cmd_train(a)
    cmd_scan(a)


def main(argv=None):
    p = argparse.ArgumentParser(prog="nifty_predictor", description="Nifty 500 multi-timeframe predictor")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in [("download", cmd_download), ("train", cmd_train), ("scan", cmd_scan),
                     ("track", cmd_track), ("demo", cmd_demo)]:
        sp = sub.add_parser(name)
        sp.set_defaults(fn=fn)
        sp.add_argument("--source", default=DEFAULT_SOURCE, choices=["yahoo", "synthetic", "broker"])
        sp.add_argument("--interval", default="all", help="5m, 15m, 1h, 1d, comma list, or all")
        sp.add_argument("--limit", type=int, default=None, help="only first N stocks (quick tests)")
        sp.add_argument("--top", type=int, default=10)
        sp.add_argument("--refresh", action="store_true", help="re-download the Nifty 500 list from NSE")
        sp.add_argument("--fast", action="store_true", help="skip permutation importance")
        sp.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
