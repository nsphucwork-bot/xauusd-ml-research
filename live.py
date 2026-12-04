"""Real-time signals only, no orders. Short trial: python live.py --max-bars 3"""
import argparse
import csv
import time
from datetime import datetime, timezone

import MetaTrader5 as mt5
import pandas as pd

import config
import connector
import params
from clean import STEP_MIN
from data import TF_MAP, to_df
from signals import apply_settings, latest_signal, load_bundle, m5_bars_needed, signal_log_path

LOG_COLS = ["bar_time_utc", "close", "p_short", "p_flat", "p_long", "signal",
            "atr", "spread_pts", "thr", "rmin", "logged_at_utc"]
SIGNAL_TEXT = {1: "BUY", -1: "SELL", 0: "-"}


def last_logged_time(path):
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path)
        return pd.Timestamp(df["bar_time_utc"].iloc[-1]) if len(df) else None
    except Exception:
        return None


def append_log(path, row: dict) -> None:
    config.LOG_DIR.mkdir(exist_ok=True)
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS)
        if new_file:
            w.writeheader()
        w.writerow(row)


def compute_latest(model, meta, symbol, closed_time: int):
    """Return the signal for the bar opened at closed_time (server epoch), built from M5 bars.

    Returns None when that bar lacks an M5 sub-bar, as research drops such bars.
    """
    tf = meta["timeframe"]
    rates = mt5.copy_rates_from_pos(symbol, TF_MAP["M5"], 0, m5_bars_needed(tf))
    if rates is None or len(rates) < m5_bars_needed(tf) // 2:
        raise RuntimeError(f"Not enough M5 bars: {mt5.last_error()}")
    m5 = to_df(rates)
    offset = pd.Timedelta(hours=params.SERVER_UTC_OFFSET_HOURS)
    target = pd.Timestamp(closed_time, unit="s")
    if m5["time"].iloc[-1] < target + pd.Timedelta(minutes=STEP_MIN[tf]):
        raise RuntimeError("M5 history has not caught up with the closed bar yet")
    res = latest_signal(model, meta, m5)
    return res if res["bar_time_utc"] == target - offset else None


def market_is_open(symbol) -> bool:
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return False
    tick_utc = tick.time - params.SERVER_UTC_OFFSET_HOURS * 3600
    return (datetime.now(timezone.utc).timestamp() - tick_utc) <= params.MARKET_STALE_SEC


def main() -> None:
    """Print and log a signal for every closed bar."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--poll", type=float, default=params.LIVE_POLL_SEC)
    ap.add_argument("--max-bars", type=int, default=0, help="stop after N bars (0 = run until stopped)")
    args = ap.parse_args()

    model, meta = load_bundle()
    apply_settings(meta)
    log_path = signal_log_path(meta)
    connector.connect()
    connector.ensure_symbol(config.SYMBOL)
    tf = TF_MAP[config.TIMEFRAME]
    print(f"Live {config.SYMBOL} {config.TIMEFRAME} | threshold={meta['thr']} rmin={meta['rmin']} | SIGNALS ONLY. Ctrl+C to stop.")
    print(meta["note"])

    last_seen, errors, n_done, warned_closed = None, 0, 0, False
    try:
        while True:
            try:
                if not market_is_open(config.SYMBOL):
                    if not warned_closed:
                        print("Market looks closed (stale tick). Waiting...")
                        warned_closed = True
                    time.sleep(30)
                    continue
                warned_closed = False

                r = mt5.copy_rates_from_pos(config.SYMBOL, tf, 0, 2)
                if r is None or len(r) < 2:
                    raise RuntimeError(f"copy_rates failed: {mt5.last_error()}")
                closed_time = int(r[0]["time"])
                if closed_time != last_seen:
                    res = compute_latest(model, meta, config.SYMBOL, closed_time)
                    last_seen = closed_time                  # only after success, so failures are retried
                    if res is None:
                        print("Bar skipped: incomplete M5 sub-bars")
                        continue
                    if last_logged_time(log_path) != pd.Timestamp(res["bar_time_utc"]):
                        res["logged_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                        append_log(log_path, res)
                    print(f"[{res['bar_time_utc']}] close={res['close']:.2f} "
                          f"P(sell/flat/buy)={res['p_short']:.2f}/{res['p_flat']:.2f}/{res['p_long']:.2f} "
                          f"=> {SIGNAL_TEXT[res['signal']]}")
                    n_done += 1
                    if args.max_bars and n_done >= args.max_bars:
                        break
                errors = 0
                time.sleep(args.poll)
            except Exception as e:
                errors += 1
                print(f"Error ({errors}): {e}")
                time.sleep(min(5 * errors, 60))
                if errors >= 3:
                    print("Reconnecting to MT5...")
                    mt5.shutdown()
                    time.sleep(2)
                    try:
                        connector.connect()
                    except Exception as e2:
                        print(f"Reconnect failed: {e2}")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        connector.shutdown()


if __name__ == "__main__":
    main()
