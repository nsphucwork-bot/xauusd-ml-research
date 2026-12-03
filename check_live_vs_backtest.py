"""Đối chiếu tín hiệu live (logs/signals.csv) với tín hiệu tính lại offline trên cùng các nến.
Cần MT5 đang mở. Chênh lệch rất nhỏ là bình thường (khác độ dài lịch sử khi tính EMA)."""
import contextlib
import io

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

import config
import connector
from clean import clean
from data import TF_MAP, to_df
from features import build_features
from signals import load_bundle, predict_probs, probs_to_signal


def main() -> None:
    log_path = config.LOG_DIR / "signals.csv"
    if not log_path.exists():
        raise SystemExit("Chưa có logs/signals.csv. Hãy chạy live.py một lúc trước.")
    log = pd.read_csv(log_path, parse_dates=["bar_time_utc"])
    model, meta = load_bundle()

    connector.connect()
    try:
        connector.ensure_symbol(config.SYMBOL)
        rates = mt5.copy_rates_from_pos(config.SYMBOL, TF_MAP[config.TIMEFRAME], 0, 4000)
        if rates is None:
            raise SystemExit(f"Không tải được nến: {mt5.last_error()}")
        raw = to_df(rates)
    finally:
        connector.shutdown()

    with contextlib.redirect_stdout(io.StringIO()):
        df = clean(raw)
    feats = build_features(df)
    X = feats[meta["features"]].replace([np.inf, -np.inf], np.nan)
    ok = X.notna().all(axis=1)
    P = predict_probs(model, X[ok])
    off = pd.DataFrame({"bar_time_utc": df.loc[ok, "time"].values,
                        "p_long_off": P[:, 2], "p_short_off": P[:, 0],
                        "signal_off": probs_to_signal(P, meta["thr"])})
    m = log.merge(off, on="bar_time_utc", how="inner")
    if m.empty:
        raise SystemExit("Không có nến nào trùng giữa log và dữ liệu tải về.")
    agree = (m["signal"] == m["signal_off"]).mean()
    dp = max((m["p_long"] - m["p_long_off"]).abs().max(), (m["p_short"] - m["p_short_off"]).abs().max())
    print(f"Số nến đối chiếu: {len(m)} | trùng tín hiệu: {agree:.1%} | chênh xác suất lớn nhất: {dp:.4f}")
    print("OK" if agree >= 0.98 and dp < 0.02 else "CẦN KIỂM TRA: live và offline lệch nhau đáng kể.")


if __name__ == "__main__":
    main()
