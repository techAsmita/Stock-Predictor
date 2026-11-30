"""Streamlit dashboard — live Nifty 500 predictions with no charts to read.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from nifty_predictor import scanner, tracker
from nifty_predictor.config import BUY_THRESHOLD, SELL_THRESHOLD, TIMEFRAMES, TZ
from nifty_predictor.model import load_metrics, model_path

st.set_page_config(page_title="Nifty 500 Predictor", page_icon="📈", layout="wide")

# Responsive tweaks: KPI values wrap instead of truncating, tabs scroll sideways,
# and on phones the KPI row becomes a 2-column grid with tighter spacing.
st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: clamp(1.25rem, 2.2vw, 2rem); }
[data-testid="stMetricValue"] > div { white-space: normal !important; overflow: visible !important;
                                      text-overflow: clip !important; line-height: 1.15; }
.stTabs [data-baseweb="tab-list"] { overflow-x: auto; flex-wrap: nowrap; scrollbar-width: none; }
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
@media (max-width: 640px) {
  .block-container { padding: 1.25rem 0.8rem 3rem !important; }
  h1 { font-size: 1.55rem !important; }
  h2, h3 { font-size: 1.1rem !important; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 0.25rem 0.75rem !important; }
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] { flex: 1 1 100% !important; min-width: 100% !important; }
  [class*="st-key-kpi_"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
      flex: 1 1 calc(50% - 0.75rem) !important; min-width: calc(50% - 0.75rem) !important; }
  [data-testid="stMetricDelta"] div { white-space: normal !important; }
  [data-testid="stMetricValue"] { font-size: 1.3rem; }
  [data-testid="stMetricLabel"] p { font-size: 0.8rem; }
}
</style>
""", unsafe_allow_html=True)


def market_status() -> tuple[bool, str]:
    now = pd.Timestamp.now(tz=TZ)
    minutes = now.hour * 60 + now.minute
    is_open = now.dayofweek < 5 and 555 <= minutes <= 930
    return is_open, now.strftime("%a %d %b %Y, %H:%M IST")


@st.cache_data(ttl=60, show_spinner=False)
def run_scan(interval: str, source: str, limit: int | None) -> pd.DataFrame:
    return scanner.scan(interval, source=source, limit=limit)


PROB_COL = st.column_config.ProgressColumn("P(outperform)", min_value=0.0, max_value=1.0, format="%.2f")
CONF_COL = st.column_config.ProgressColumn("Confidence", min_value=0.0, max_value=1.0, format="%.2f")
SHOW = ["symbol", "close", "prob_up", "signal", "confidence", "exp_move_%", "rsi", "chg_last_bar_%", "vol_spike"]
CFG = {"prob_up": PROB_COL, "confidence": CONF_COL,
       "close": st.column_config.NumberColumn("Close ₹", format="%.2f"),
       "exp_move_%": st.column_config.NumberColumn("Exp. move %", format="%+.2f"),
       "chg_last_bar_%": st.column_config.NumberColumn("Last bar %", format="%+.2f"),
       "vol_spike": st.column_config.NumberColumn("Vol × avg", format="%.2f")}


def colour_signal(v):
    return {"BUY": "color:#0a7d32;font-weight:600", "SELL": "color:#c0262d;font-weight:600"}.get(v, "color:#777")


# ------------------------------- sidebar ---------------------------------- #
with st.sidebar:
    st.header("Settings")
    source = st.radio("Data source", ["yahoo", "synthetic"],
                      index=0 if os.getenv("NP_SOURCE", "yahoo") == "yahoo" else 1,
                      help="yahoo = live NSE prices. synthetic = offline demo data.")
    trained = [i for i in TIMEFRAMES if model_path(i).exists()]
    intervals = st.multiselect("Timeframes", list(TIMEFRAMES), default=trained or ["15m"])
    limit = st.number_input("Stocks to scan (0 = all 500)", 0, 500, 0, step=50)
    min_conf = st.slider("Min confidence to show", 0.0, 1.0, 0.0, 0.05)
    auto = st.toggle("Auto-refresh", value=False)
    every = st.select_slider("Refresh every", [60, 120, 300, 900], value=300,
                             format_func=lambda s: f"{s // 60} min")
    if st.button("Scan now", type="primary", width="stretch"):
        run_scan.clear()
    st.caption(f"BUY if P(outperform) ≥ {BUY_THRESHOLD:.2f} · SELL if ≤ {SELL_THRESHOLD:.2f}")

missing = [i for i in intervals if not model_path(i).exists()]
if missing:
    st.error(f"No trained model for {', '.join(missing)}. Run `python -m nifty_predictor train "
             f"--interval {','.join(missing)}` first.")
    st.stop()

# -------------------------------- header ---------------------------------- #
is_open, now_txt = market_status()
c1, c2 = st.columns([3, 1])
c1.title("📈 Nifty 500 Live Predictor")
c1.caption("Direction forecasts for every Nifty 500 stock — the model reads the indicators so you don't have to.")
c2.metric("NSE market", "OPEN" if is_open else "CLOSED", now_txt, delta_color="off")
if source == "synthetic":
    st.warning("Demo mode: synthetic prices, not real market data.")


def dashboard():
    results: dict[str, pd.DataFrame] = {}
    with st.spinner("Scanning stocks…"):
        for iv in intervals:
            try:
                results[iv] = run_scan(iv, source, int(limit) or None)
            except Exception as exc:
                st.error(f"{iv}: scan failed — {exc}")
    if not results:
        return
    for df in results.values():
        tracker.log_predictions(df, source)

    tabs = st.tabs([f"⏱ {iv}" for iv in results] + ["🧭 Consensus", "📊 Model report", "✅ Track record"])

    for tab, (iv, df) in zip(tabs, results.items()):
        with tab:
            view = df[df["confidence"] >= min_conf]
            k = st.container(key=f"kpi_{iv}").columns(5)
            k[0].metric("Horizon", TIMEFRAMES[iv].label)
            k[1].metric("BUY signals", int((df["signal"] == "BUY").sum()))
            k[2].metric("SELL signals", int((df["signal"] == "SELL").sum()))
            k[3].metric("Market breadth", f"{(df['prob_up'] > 0.5).mean():.0%} bullish")
            fmt = "%H:%M" if TIMEFRAMES[iv].intraday else "%d %b"
            k[4].metric("Last closed bar", pd.Timestamp(df["bar_time"].iat[0]).strftime(fmt))
            if df["late_session"].iat[0]:
                st.info("Last bars of the session: these intraday calls may not play out before 15:30 close.")
            left, right = st.columns(2)
            with left:
                st.subheader("🟢 Top BUY")
                top = view[view["signal"] == "BUY"].head(15)[SHOW]
                st.dataframe(top.style.map(colour_signal, subset=["signal"]), column_config=CFG,
                             hide_index=True, width="stretch")
            with right:
                st.subheader("🔴 Top SELL")
                bot = view[view["signal"] == "SELL"].sort_values("prob_up").head(15)[SHOW]
                st.dataframe(bot.style.map(colour_signal, subset=["signal"]), column_config=CFG,
                             hide_index=True, width="stretch")
            with st.expander(f"All {len(view)} stocks"):
                q = st.text_input("Search symbol", key=f"q_{iv}").upper()
                allv = view[view["symbol"].str.contains(q)] if q else view
                st.dataframe(allv[SHOW].style.map(colour_signal, subset=["signal"]), column_config=CFG,
                             hide_index=True, width="stretch", height=420)
                st.download_button("Download CSV", allv.to_csv(index=False), f"signals_{iv}.csv", key=f"dl_{iv}")

    with tabs[len(results)]:
        st.subheader("Multi-timeframe consensus")
        st.caption("Score from −100 (all timeframes strongly bearish) to +100 (all strongly bullish). "
                   "Agreement across timeframes is a stronger signal than any single one.")
        cons = scanner.consensus(results)
        # key columns first so narrow screens see the verdict without scrolling
        cons = cons[["symbol", "score", "view"] + list(results) + ["agree_up", "agree_down"]]
        cfg = {iv: st.column_config.ProgressColumn(iv, min_value=0.0, max_value=1.0, format="%.2f") for iv in results}
        cfg["score"] = st.column_config.NumberColumn("Score", format="%+.1f")
        a, b = st.columns(2)
        a.markdown("**Strongest bullish agreement**")
        a.dataframe(cons.head(15), column_config=cfg, hide_index=True, width="stretch")
        b.markdown("**Strongest bearish agreement**")
        b.dataframe(cons.tail(15).iloc[::-1], column_config=cfg, hide_index=True, width="stretch")

    with tabs[len(results) + 1]:
        st.subheader("Out-of-sample model performance")
        st.caption("Measured on the most recent 20% of history, which the model never saw during training.")
        rows = []
        for iv in results:
            m = load_metrics(iv)
            if m:
                rows.append({"timeframe": iv, "predicts": m["horizon"], "stocks": m["symbols"],
                             "accuracy": m["accuracy"], "baseline": m["baseline_accuracy"], "AUC": m["roc_auc"],
                             "signal accuracy": m["signal_accuracy"], "signal coverage": m["signal_coverage"],
                             "BUY avg move (bps)": m["avg_fwd_ret_buy_bps"],
                             "SELL avg move (bps)": m["avg_fwd_ret_sell_bps"],
                             "top10−bottom10 (bps)": m["top10_minus_bottom10_bps"],
                             "trained": m["trained_at"]})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.3f")
                                        for c in ["accuracy", "baseline", "AUC", "signal accuracy", "signal coverage"]}
                         | {c: st.column_config.NumberColumn(format="%+.1f")
                            for c in ["BUY avg move (bps)", "SELL avg move (bps)", "top10−bottom10 (bps)"]})
            pick = st.selectbox("Feature importance for", [r["timeframe"] for r in rows])
            fi = (load_metrics(pick) or {}).get("feature_importance")
            if fi:
                st.bar_chart(pd.Series(fi).head(15).sort_values(), horizontal=True)
            else:
                st.info("Train without --fast to compute feature importance.")

    with tabs[len(results) + 2]:
        st.subheader("Live track record")
        st.caption("Every prediction is logged; once its horizon passes it's graded against what really happened.")
        if st.button("Grade past predictions"):
            with st.spinner("Checking outcomes…"):
                g = tracker.grade(source)
            if g.empty:
                st.info("Nothing to grade yet — keep the scanner running past the prediction horizon.")
            else:
                st.dataframe(tracker.summary(g), hide_index=True, width="stretch")
                st.dataframe(g.tail(200), hide_index=True, width="stretch")

    st.caption("⚠️ Educational project, not investment advice. Markets are noisy; a 55% hit rate is already a real edge.")


if auto:
    st.fragment(run_every=every)(dashboard)()
else:
    dashboard()
