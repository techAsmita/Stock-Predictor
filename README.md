<div align="center">

<img src="docs/assets/logo.svg" width="80" alt="Nifty 500 Live Predictor logo" />

# Nifty 500 Live Predictor

**Multi-timeframe direction forecasts for every Nifty 500 stock, without reading a single candlestick.**

The model reads the indicators. You get a ranked list of BUY / SELL / HOLD calls for all 500 stocks on 5-minute, 15-minute, 1-hour and daily charts.

[![tests](https://github.com/techAsmita/Stock-Predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/techAsmita/Stock-Predictor/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Gradient%20Boosting-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/Data-NSE%20via%20Yahoo%20Finance-6001D2)

</div>

![Nifty 500 Live Predictor on desktop, tablet and phone](docs/screenshots/responsive.png)

<div align="center">

**498 stocks scanned live** · **34 features** · **4 timeframes** · **5m signals right 58% of the time out-of-sample**

</div>

## Contents

- [What it does](#what-it-does)
- [Results on real NSE data](#results-on-real-nse-data)
- [Screenshots](#screenshots)
- [How it works](#how-it-works)
- [Features the model reads](#features-the-model-reads)
- [Tech stack](#tech-stack)
- [Run locally](#run-locally)
- [Command reference](#command-reference)
- [Project structure](#project-structure)
- [Limitations and next steps](#limitations-and-next-steps)
- [Author](#author)

## What it does

1. **Builds the stock list.** It downloads the official Nifty 500 list from NSE, with a bundled fallback if NSE can't be reached.
2. **Reads the chart for you.** Everything a trader looks at, such as trend, RSI, MACD, Bollinger Bands, candle shape, volume spikes and market direction, becomes 34 numbers the model reads.
3. **Predicts per timeframe.** A separate model for each of 5m, 15m, 1h and 1d estimates whether each stock will **beat the median Nifty 500 stock** over the next few bars.
4. **Scans live.** It fetches fresh candles, **drops the candle that is still forming**, and ranks all 500 stocks by probability.
5. **Combines timeframes.** A consensus score from −100 to +100 highlights stocks where every timeframe agrees.
6. **Keeps itself honest.** Every live call is logged and graded once its horizon has passed, which gives a real track record rather than only a backtest.

| Timeframe | Each prediction covers | Training history |
|---|---|---|
| **5m** | next 15 minutes | 60 days |
| **15m** | next 1 hour | 60 days |
| **1h** | next ~1 session | 2 years |
| **1d** | next 5 sessions | 10 years |

## Results on real NSE data

Trained on 30 Nov 2026 on all Nifty 500 stocks (498–500 with data). All results are **out-of-sample**: they come from the most recent 20% of history, which the model never saw, with a purge gap so no label leaks across the split.

![BUY/SELL signal accuracy: edge over a coin flip](docs/assets/signal_accuracy.png)

![Top-10 vs bottom-10 picks: edge over random](docs/assets/ranking_hit_rate.png)

| | **5m** | **15m** | **1d** |
|---|---|---|---|
| Predicts | next 15 min | next 1 hour | next 5 sessions |
| Test rows | 309,704 | 84,603 | 193,376 |
| AUC | **0.558** | 0.528 | 0.525 |
| Accuracy / baseline | **54.0%** / 50.2% | 52.0% / 50.2% | 50.4% / 52.0% |
| BUY/SELL signal accuracy | **58.0%** | 55.2% | 51.5% |
| Bars with a signal | 32% | 10% | 42% |
| Top-10 minus bottom-10 | **+7.5 bps** | +3.4 bps | **+62.7 bps** |
| Top-10 beats bottom-10 | **74%** | 55% | 61% |

**How to read this**

- **5m has the clearest edge.** It beats the baseline by 4 points on more than 300,000 unseen rows, and its top-ranked stocks beat its bottom-ranked ones in 74% of test periods. Its strongest drivers are where the candle closed within its range, wick shape, and the stock's move against the rest of the market. Together these capture the well-known short-term reversal effect.
- **15m is selective.** It signals on only 10% of bars, and those signals are right 55% of the time.
- **1d works as a ranker.** Its plain accuracy is below baseline, but its top-10 stocks beat its bottom-10 by about **0.6% over 5 days**. Use it through the ranking and the Consensus tab.
- **1h** is fully supported by the code and trains in the same way once its 2-year hourly history has been downloaded.

> For context: on short-horizon stock direction, 52–56% out-of-sample is a meaningful edge. Anything far above 60% usually means future data has leaked into training, and this project has a test (`test_no_lookahead_in_features`) that checks for that.

## Screenshots

### Desktop (live NSE data)

| 5-minute signals | Multi-timeframe consensus |
|---|---|
| ![5m signals](docs/screenshots/desktop-signals-5m.png) | ![Consensus](docs/screenshots/desktop-consensus.png) |
| **15-minute signals** | **Daily signals** |
| ![15m signals](docs/screenshots/desktop-signals-15m.png) | ![1d signals](docs/screenshots/desktop-signals-1d.png) |
| **Model report** | **Feature importance (5m)** |
| ![Model report](docs/screenshots/desktop-model-report.png) | ![Feature importance](docs/screenshots/desktop-feature-importance.png) |

### Tablet and phone

The dashboard adapts to small screens. The KPI row becomes a 2-column grid, the header stacks, tabs scroll sideways and tables put the verdict columns first. These layout previews were captured in the built-in demo mode, which uses synthetic prices.

| Phone · 5m | Phone · 15m | Phone · Consensus |
|---|---|---|
| ![](docs/screenshots/phone-signals-5m.png) | ![](docs/screenshots/phone-signals-15m.png) | ![](docs/screenshots/phone-consensus.png) |

| Tablet · 5m | Tablet · 15m | Tablet · Consensus |
|---|---|---|
| ![](docs/screenshots/tablet-signals-5m.png) | ![](docs/screenshots/tablet-signals-15m.png) | ![](docs/screenshots/tablet-consensus.png) |

## How it works

```mermaid
flowchart TD
    A[NSE Nifty 500 list] --> B[OHLCV candles<br/>Yahoo Finance or broker API]
    B --> C[34 scale-free features<br/>trend · momentum · volatility · candles · volume · market]
    C --> D[Target: beats the median stock<br/>over the next horizon?]
    D --> E[Gradient-boosted model<br/>one per timeframe, pooled over 500 stocks]
    E --> F[Out-of-time evaluation<br/>last 20% held out + purge gap]
    E --> G[Live scanner<br/>latest closed candle only]
    G --> H[Multi-timeframe consensus]
    G --> I[Prediction log]
    I --> J[Graded track record]
    H --> K[Streamlit dashboard]
    J --> K
```

**Design decisions**

- **One pooled model per timeframe.** Training one model on all 500 stocks gives about 500× more examples than training one per stock. Scale-free features (returns, ratios, percentiles) make a ₹50 stock and a ₹25,000 stock directly comparable.
- **A relative target.** Predicting "beats the median stock" rather than "goes up" removes market-wide swings, which dominate short histories. A first version with a plain up/down target scored below baseline; switching targets fixed that. Set `NP_RELATIVE=0` to use the plain up/down target.
- **Noise filtering.** Moves smaller than 0.2× expected volatility are dropped from training, and intraday targets never cross the overnight gap.
- **No look-ahead.** Features use only past bars, the still-forming candle is never used live, and a unit test checks that adding future bars doesn't change past features.

## Features the model reads

| Group | Features |
|---|---|
| Momentum | log returns over 1, 3, 6, 12 and 24 bars |
| Trend | distance from SMA 10 / 20 / 50, SMA 10/20 cross, EMA 12/26 cross |
| Oscillators | RSI 14, Stochastic %K, Williams %R, MACD histogram |
| Volatility | ATR %, 20-bar volatility, Bollinger %B and width, bar range |
| Candle shape | body %, upper wick, lower wick, close location in range |
| Volume | volume vs 20-bar average, OBV slope |
| Breakout | distance from 20-bar high / low |
| Market context | Nifty 50 returns, return relative to the index |
| Cross-section | percentile rank vs all other stocks at the same moment |
| Time | time of day, day of week |

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ |
| Data | yfinance (NSE `.NS` tickers, Nifty 50 `^NSEI`); broker API hook for Zerodha Kite / Upstox |
| Features | pandas, NumPy |
| Model | scikit-learn `HistGradientBoostingClassifier`, permutation importance |
| Dashboard | Streamlit, responsive CSS |
| Tests / CI | pytest (8 tests), GitHub Actions |

## Run locally

Requirements: Python 3.11 or newer.

```bash
git clone https://github.com/techAsmita/Stock-Predictor.git
cd Stock-Predictor
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Try it offline in about a minute** (synthetic data, no internet needed):

```bash
python -m nifty_predictor demo
```

**Real NSE data:**

```bash
python -m nifty_predictor download --interval all    # ~500 stocks, 4 timeframes
python -m nifty_predictor train    --interval all
streamlit run app.py                                 # opens http://localhost:8501
```

**Run the tests:** `python -m pytest -q`

Retrain intraday models daily after the 15:30 close, and the daily model weekly. For example, with cron (IST):

```bash
0 16 * * 1-5 cd /path/to/Stock-Predictor && python -m nifty_predictor download --interval 5m,15m,1h && python -m nifty_predictor train --interval 5m,15m,1h
```

## Command reference

| Command | What it does |
|---|---|
| `download --interval 5m,15m` | Fetch and cache historical candles |
| `train --interval all` | Train, evaluate out-of-sample, and save models and metrics |
| `scan --interval all --top 15` | Live scan of all stocks, plus consensus when several timeframes are given |
| `track` | Grade past live predictions against what happened |
| `demo` | Run the full pipeline offline on synthetic data |

Useful flags: `--limit 50` (first 50 stocks only), `--fast` (skip feature importance), `--source synthetic` and `-v` (verbose).

## Project structure

```
Stock-Predictor/
├── app.py                  Streamlit dashboard (responsive)
├── nifty_predictor/
│   ├── config.py           timeframes, horizons, thresholds
│   ├── universe.py         Nifty 500 constituents (NSE + fallback)
│   ├── data.py             Yahoo / broker / synthetic OHLCV loaders
│   ├── features.py         34 features + relative target
│   ├── model.py            training, out-of-time evaluation, persistence
│   ├── scanner.py          live predictions + consensus
│   ├── tracker.py          prediction log and grading
│   └── __main__.py         command-line interface
├── tests/test_pipeline.py  8 tests, incl. no-look-ahead and session-boundary checks
├── docs/                   screenshots, charts, logo
└── .github/workflows/      CI
```

## Limitations and next steps

- **Intraday history is short.** Yahoo serves only 60 days of 5m and 15m candles, so the intraday test window covers about 12 trading days. Longer history from a broker API would make the evaluation stronger.
- **Costs aren't modelled.** The 5m edge (+7.5 bps per bar) is close to the size of brokerage and slippage. This is a prediction and research tool, not a proven trading system.
- **Live data has a small delay.** Yahoo can lag by a few minutes. `fetch_broker()` in `data.py` is the hook for real-time Kite Connect or Upstox candles.
- **Next steps:** probability calibration, walk-forward retraining, sector-neutral ranking, and an alerts channel (Telegram or email) for high-consensus calls.

> ⚠️ Educational and research project. Not investment advice.

## Author

**Asmita Roy** · Computer Engineering, Thapar Institute of Engineering & Technology

[GitHub @techAsmita](https://github.com/techAsmita) · [LinkedIn](https://www.linkedin.com/in/techasmita/)
