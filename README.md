# Nifty 500 Live Predictor

Predicts the next move of all **500 Nifty 500 stocks** on the live market across **four timeframes: 5 min, 15 min, 1 hour and 1 day**. Nobody has to read a candlestick chart or an indicator. The model reads them, and the dashboard shows a ranked list of BUY / SELL / HOLD calls with probabilities.

| Timeframe | Each prediction covers | Training history (Yahoo limit) |
|---|---|---|
| 5m  | next 15 minutes (3 bars) | 60 days |
| 15m | next 1 hour (4 bars) | 60 days |
| 1h  | next ~1 session (6 bars) | 730 days |
| 1d  | next 5 sessions | 10 years |

![Live 5-minute signals](docs/dashboard_5m.png)

## Results on real NSE data (trained 30 Nov 2026)

All numbers are **out-of-sample**. They are measured on the most recent 20% of history, which the model never saw during training. The training set is all Nifty 500 stocks, about 500 of them.

| Timeframe | Test rows | Accuracy vs baseline | AUC | BUY/SELL signal accuracy (share of bars) | Top-10 minus bottom-10 per bar |
|---|---|---|---|---|---|
| **5m** (next 15 min) | 309,704 | **54.0%** vs 50.2% | **0.558** | **58.0%** (32%) | **+7.5 bps**, positive 74% of the time |
| 15m (next 1 hour) | 84,603 | 52.0% vs 50.2% | 0.528 | 55.2% (10%) | +3.4 bps, positive 55% of the time |
| 1d (next 5 sessions) | 193,376 | 50.4% vs 52.0% | 0.525 | 51.5% (42%) | **+62.7 bps**, positive 61% of the time |

**How to read this**
- **5m has the clearest edge.** The stocks it ranks highest beat the ones it ranks lowest in 74% of test periods. Its strongest drivers are where the candle closed within its range, wick shape, and the stock's move against the rest of the market. Together these capture the well-known short-term reversal effect.
- **15m is cautious.** It signals on only 10% of bars, and those signals are right 55% of the time.
- **1d is a ranker, not a BUY/SELL signal.** Its plain accuracy is below baseline, but the stocks it ranks highest beat the ones it ranks lowest by about 0.6% over 5 days. Use it through the ranking and the Consensus tab.
- The **1h** model is supported by the code. Train it once the 2-year hourly history has been downloaded: `python -m nifty_predictor download --interval 1h` followed by `train --interval 1h`.

**Caveats:** Yahoo serves only 60 days of intraday history, so the intraday test window covers only about 12 trading days. The 5m edge is close to the size of brokerage and slippage costs. Treat this as a prediction and research tool, not a proven trading system.

| Multi-timeframe consensus | Model report |
|---|---|
| ![Consensus](docs/consensus.png) | ![Model report](docs/model_report.png) |

## How it works

```
NSE Nifty 500 list ─► OHLCV (yfinance / broker API) ─► 34 indicator features ─► gradient-boosted model per timeframe
                                                                                          │
                     Streamlit dashboard ◄── multi-timeframe consensus ◄── live scanner (latest closed bar)
                                                                                          │
                                                       prediction log ─► graded once the horizon passes (live track record)
```

1. **Universe:** the official constituent CSV is downloaded from NSE and cached. If NSE can't be reached, a bundled list of about 110 liquid names is used.
2. **Features (`features.py`):** these are what a trader would see on a chart, turned into numbers. They cover returns over 1–24 bars, distance from the 10/20/50 SMAs, EMA crossovers, RSI, Stochastic, Williams %R, MACD histogram, ATR, Bollinger %B and width, candle body and wick shape, volume spikes, OBV, 20-bar breakout distance, Nifty 50 market returns, how the stock ranks against the other 499 at the same moment, time of day and day of week. Every feature is scale-free, so a ₹100 stock and a ₹10,000 stock are directly comparable.
3. **Target:** will this stock **beat the median Nifty 500 stock** over the next `horizon` bars? Predicting relative performance removes market-wide swings, which dominate short histories and made a plain up/down target unreliable. Set `NP_RELATIVE=0` to switch back to plain up/down. Moves too small to matter (below 0.2× expected volatility) are left out of training. For 5m and 15m, targets that would cross the overnight gap are also excluded.
4. **Model (`model.py`):** each timeframe has one `HistGradientBoostingClassifier` trained on all stocks together. Pooling gives about 500× more examples than training one model per stock.
5. **Honest evaluation:** the newest 20% of history is held out, and a purge gap separates it from training, so no label leaks across the split. The report gives accuracy against the majority-class baseline, AUC, signal hit rate, average forward return after BUY and after SELL, and the top-10 minus bottom-10 spread at each timestamp.
6. **Live scan (`scanner.py`):** the scanner fetches fresh bars and **drops the candle that is still forming**, then predicts from the last closed bar. Halted or stale symbols are skipped.
7. **Consensus:** the probabilities from all four timeframes are combined into a score from −100 to +100. A stock that is bullish on 5m, 15m, 1h and 1d is a stronger call than one that is bullish on a single timeframe.
8. **Track record (`tracker.py`):** every live call is logged and later graded against what actually happened.

## Quick start

```bash
pip install -r requirements.txt

# Offline demo (synthetic data, no internet) – about a minute
python -m nifty_predictor demo

# Real NSE data
python -m nifty_predictor download --interval all     # all 500 stocks, 4 timeframes
python -m nifty_predictor train    --interval all
python -m nifty_predictor scan     --interval all --top 15

# Dashboard
streamlit run app.py
```

Useful flags are `--limit 50` (use only the first 50 stocks for quick runs), `--fast` (skip feature importance) and `--source synthetic`. Run `python -m nifty_predictor track` to grade past live predictions.

Retrain often. Intraday models should be retrained daily after the 15:30 close, and the daily model weekly:

```bash
# cron (IST): retrain intraday models every weekday at 16:00
0 16 * * 1-5 cd /path/to/repo && python -m nifty_predictor download --interval 5m,15m,1h && python -m nifty_predictor train --interval 5m,15m,1h
```

## Dashboard

- **Timeframe tabs:** market breadth, BUY and SELL counts, the top 15 BUY and SELL stocks with P(outperform), confidence, expected move, RSI and volume spike, plus the full searchable table of 500 stocks with CSV export.
- **Consensus:** the stocks where all timeframes agree.
- **Model report:** out-of-sample metrics and feature importance.
- **Track record:** live accuracy of past calls.
- The dashboard can auto-refresh every 1–15 minutes while the market is open.

## Live data

Yahoo Finance is free but can lag by a few minutes. To get true real-time candles, implement `fetch_broker()` in `nifty_predictor/data.py` using Zerodha Kite Connect or the Upstox API, return the same long format, and run with `--source broker`. Nothing else needs to change.

## Project layout

```
nifty_predictor/
  config.py     timeframes, horizons, thresholds
  universe.py   Nifty 500 constituents (NSE + fallback)
  data.py       Yahoo / broker / synthetic OHLCV loaders
  features.py   34 indicator features + target
  model.py      training, out-of-time evaluation, persistence
  scanner.py    live predictions + multi-timeframe consensus
  tracker.py    live prediction log and grading
  __main__.py   CLI
app.py          Streamlit dashboard
tests/          pytest suite (no internet needed)
```

## Expectations

Short-term price direction is mostly noise. On real data, an out-of-sample accuracy of 52–56% is already a meaningful edge, and anything above about 60% on intraday bars usually means look-ahead leakage. The demo's synthetic data contains planted patterns, so its metrics are higher than real markets will give. Judge the model by the **live track record** and the BUY/SELL return spread, not by the demo. This is an educational and research project, not investment advice. It ignores brokerage, slippage and taxes.
