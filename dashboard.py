"""Dashboard đơn giản. Chạy:  streamlit run dashboard.py   (mở live.py ở cửa sổ CMD khác)"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config

LOG = config.LOG_DIR / "signals.csv"
NAMES = {1: "MUA (LONG)", -1: "BÁN (SHORT)", 0: "ĐỨNG NGOÀI"}

st.set_page_config(page_title="Tín hiệu XAUUSD", layout="wide")
st.title(f"{config.SYMBOL} {config.TIMEFRAME}: tín hiệu real-time (DEMO, chưa đặt lệnh)")


@st.fragment(run_every="5s")
def show():
    if not LOG.exists():
        st.info("Chưa có log. Hãy chạy: python live.py")
        return
    df = pd.read_csv(LOG, parse_dates=["bar_time_utc"])
    if df.empty:
        st.info("Log còn trống, chờ nến đầu tiên đóng.")
        return
    last = df.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tín hiệu mới nhất", NAMES[int(last["signal"])])
    c2.metric("Giá đóng", f"{last['close']:.2f}")
    c3.metric("P(mua) / P(bán)", f"{last['p_long']:.2f} / {last['p_short']:.2f}")
    c4.metric("Nến (UTC)", str(last["bar_time_utc"]))

    tail = df.tail(200)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(tail["bar_time_utc"], tail["close"], lw=1, color="gray")
    for s, mk, col, lab in [(1, "^", "green", "Mua"), (-1, "v", "red", "Bán")]:
        m = tail[tail["signal"] == s]
        ax.scatter(m["bar_time_utc"], m["close"], marker=mk, c=col, s=70, label=lab, zorder=3)
    ax.legend()
    fig.autofmt_xdate()
    st.pyplot(fig)
    plt.close(fig)

    st.line_chart(tail.set_index("bar_time_utc")[["p_long", "p_short"]])
    st.subheader("20 tín hiệu gần nhất")
    st.dataframe(df.tail(20).iloc[::-1])


show()
