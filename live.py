"""Ngày 4: chạy real-time, CHỈ PHÁT TÍN HIỆU (không đặt lệnh). Dừng bằng Ctrl+C.
Chạy thử ngắn:  python live.py --max-bars 3"""
import argparse
import contextlib
import csv
import io
import time
from datetime import datetime, timezone

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

import config
import connector
import params
from clean import clean
from data import TF_MAP, to_df
from features import build_features
from signals import load_bundle, predict_probs, probs_to_signal

LOG_PATH = config.LOG_DIR / "signals.csv"
LOG_COLS = ["bar_time_utc", "close", "p_short", "p_flat", "p_long", "signal",
            "atr", "spread_pts", "thr", "logged_at_utc"]
SIGNAL_TEXT = {1: "MUA", -1: "BAN", 0: "-"}


def last_logged_time():
    if not LOG_PATH.exists():
        return None
    try:
        df = pd.read_csv(LOG_PATH)
        return pd.Timestamp(df["bar_time_utc"].iloc[-1]) if len(df) else None
    except Exception:
        return None


def append_log(row: dict) -> None:
    config.LOG_DIR.mkdir(exist_ok=True)
    new_file = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        if new_file:
            w.writeheader()
        w.writerow(row)


def compute_latest(model, meta, symbol, tf) -> dict:
    """Tải nến, làm sạch, tính feature và dự đoán cho NẾN VỪA ĐÓNG (đúng pipeline lúc train)."""
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, params.LIVE_BARS)
    if rates is None or len(rates) < 600:
        raise RuntimeError(f"Không tải đủ nến: {mt5.last_error()}")
    raw = to_df(rates)
    with contextlib.redirect_stdout(io.StringIO()):   # tắt log của clean() cho gọn
        df = clean(raw)                               # clean() tự bỏ nến đang hình thành
    feats = build_features(df)
    X = feats.iloc[[-1]][meta["features"]].replace([np.inf, -np.inf], np.nan)
    if X.isna().any().any():
        raise RuntimeError("Feature có NaN ở nến mới nhất, bỏ qua nến này")
    P = predict_probs(model, X)
    sig = int(probs_to_signal(P, meta["thr"])[0])
    return dict(bar_time_utc=df["time"].iloc[-1], close=float(df["close"].iloc[-1]),
                p_short=float(P[0, 0]), p_flat=float(P[0, 1]), p_long=float(P[0, 2]),
                signal=sig, atr=float(feats["atr"].iloc[-1]),
                spread_pts=float(df["spread"].iloc[-1]) if "spread" in df.columns else np.nan,
                thr=meta["thr"])


def market_is_open(symbol) -> bool:
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return False
    tick_utc = tick.time - params.SERVER_UTC_OFFSET_HOURS * 3600
    return (datetime.now(timezone.utc).timestamp() - tick_utc) <= params.MARKET_STALE_SEC


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll", type=float, default=params.LIVE_POLL_SEC)
    ap.add_argument("--max-bars", type=int, default=0, help="Dừng sau N nến (0 = chạy mãi)")
    args = ap.parse_args()

    model, meta = load_bundle()
    connector.connect()
    connector.ensure_symbol(config.SYMBOL)
    tf = TF_MAP[config.TIMEFRAME]
    print(f"Chạy live {config.SYMBOL} {config.TIMEFRAME} | ngưỡng={meta['thr']} | CHỈ PHÁT TÍN HIỆU. Ctrl+C để dừng.")

    last_seen, errors, n_done, warned_closed = None, 0, 0, False
    try:
        while True:
            try:
                if not market_is_open(config.SYMBOL):
                    if not warned_closed:
                        print("Thị trường có vẻ đang đóng cửa (tick cũ). Chờ...")
                        warned_closed = True
                    time.sleep(30)
                    continue
                warned_closed = False

                r = mt5.copy_rates_from_pos(config.SYMBOL, tf, 0, 2)
                if r is None or len(r) < 2:
                    raise RuntimeError(f"copy_rates lỗi: {mt5.last_error()}")
                closed_time = int(r[0]["time"])
                if closed_time != last_seen:
                    last_seen = closed_time
                    res = compute_latest(model, meta, config.SYMBOL, tf)
                    if last_logged_time() != pd.Timestamp(res["bar_time_utc"]):
                        res["logged_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                        append_log(res)
                    print(f"[{res['bar_time_utc']}] close={res['close']:.2f} "
                          f"P(bán/ngoài/mua)={res['p_short']:.2f}/{res['p_flat']:.2f}/{res['p_long']:.2f} "
                          f"=> {SIGNAL_TEXT[res['signal']]}")
                    n_done += 1
                    if args.max_bars and n_done >= args.max_bars:
                        break
                errors = 0
                time.sleep(args.poll)
            except Exception as e:
                errors += 1
                print(f"Lỗi ({errors}): {e}")
                time.sleep(min(5 * errors, 60))
                if errors >= 3:
                    print("Thử kết nối lại MT5...")
                    mt5.shutdown()
                    time.sleep(2)
                    try:
                        connector.connect()
                    except Exception as e2:
                        print(f"Kết nối lại thất bại: {e2}")
    except KeyboardInterrupt:
        print("\nĐã dừng.")
    finally:
        connector.shutdown()


if __name__ == "__main__":
    main()
