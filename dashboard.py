"""Streamlit view of the exported model's signal log: streamlit run dashboard.py (run live.py in another terminal)."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
from signals import apply_settings, load_bundle, signal_log_path

_, META = load_bundle()
apply_settings(META)
LOG = signal_log_path(META)
NAMES = {1: "BUY (LONG)", -1: "SELL (SHORT)", 0: "FLAT"}

st.set_page_config(page_title="XAUUSD signals", layout="wide")
st.title(f"{config.SYMBOL} {config.TIMEFRAME}: real-time signals (demo, no orders)")


@st.fragment(run_every="5s")
def show():
    if not LOG.exists():
        st.info("No log yet. Run: python live.py")
        return
    df = pd.read_csv(LOG, parse_dates=["bar_time_utc"])
    if df.empty:
        st.info("The log is empty; waiting for the first closed bar.")
        return
    last = df.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest signal", NAMES[int(last["signal"])])
    c2.metric("Close", f"{last['close']:.2f}")
    c3.metric("P(buy) / P(sell)", f"{last['p_long']:.2f} / {last['p_short']:.2f}")
    c4.metric("Bar (UTC)", str(last["bar_time_utc"]))

    tail = df.tail(200)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(tail["bar_time_utc"], tail["close"], lw=1, color="gray")
    for s, mk, col, lab in [(1, "^", "green", "Buy"), (-1, "v", "red", "Sell")]:
        m = tail[tail["signal"] == s]
        ax.scatter(m["bar_time_utc"], m["close"], marker=mk, c=col, s=70, label=lab, zorder=3)
    ax.legend()
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    st.line_chart(tail.set_index("bar_time_utc")[["p_long", "p_short"]])
    st.subheader("Last 20 signals")
    st.dataframe(df.tail(20).iloc[::-1])


show()
