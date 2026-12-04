"""Compare logged live signals with signals recomputed offline (needs MT5; tiny EMA differences are normal)."""
import MetaTrader5 as mt5
import numpy as np
import pandas as pd

import config
import connector
from data import TF_MAP, to_df
from features import build_features
from signals import apply_settings, live_bars, load_bundle, make_signal, predict_probs, signal_log_path


def main() -> None:
    """Print signal agreement and the largest probability difference."""
    model, meta = load_bundle()
    apply_settings(meta)
    log_path = signal_log_path(meta)
    if not log_path.exists():
        raise SystemExit(f"{log_path} not found. Run live.py first.")
    log = pd.read_csv(log_path, parse_dates=["bar_time_utc"])

    connector.connect()
    try:
        connector.ensure_symbol(config.SYMBOL)
        rates = mt5.copy_rates_from_pos(config.SYMBOL, TF_MAP["M5"], 0, 50_000)
        if rates is None:
            raise SystemExit(f"Could not load bars: {mt5.last_error()}")
        m5 = to_df(rates)
    finally:
        connector.shutdown()

    df = live_bars(m5, meta["timeframe"])
    feats = build_features(df)
    X = feats[meta["features"]].replace([np.inf, -np.inf], np.nan)
    ok = X.notna().all(axis=1)
    P = predict_probs(model, X[ok])
    ds = df.loc[ok].assign(atr=feats.loc[ok, "atr"])
    off = pd.DataFrame({"bar_time_utc": ds["time"].values,
                        "p_long_off": P[:, 2], "p_short_off": P[:, 0],
                        "signal_off": make_signal(P, ds, meta["thr"], meta["rmin"])})
    m = log.merge(off, on="bar_time_utc", how="inner")
    if m.empty:
        raise SystemExit("No bar appears in both the log and the downloaded data.")
    agree = (m["signal"] == m["signal_off"]).mean()
    dp = max((m["p_long"] - m["p_long_off"]).abs().max(), (m["p_short"] - m["p_short_off"]).abs().max())
    print(f"Bars compared: {len(m)} | signal agreement: {agree:.1%} | largest probability gap: {dp:.4f}")
    print("OK" if agree >= 0.98 and dp < 0.02 else "CHECK: live and offline results differ materially.")


if __name__ == "__main__":
    main()
