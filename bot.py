"""Demo-account trading loop with risk checks.

  python bot.py                      dry run: log decisions, send nothing
  python bot.py --send               send orders to the demo account
  python bot.py --send --max-bars 3  short trial
Emergency stop: create STOP.txt in the project folder, or press Ctrl+C.
"""
import argparse
import csv
import json
import time
from datetime import datetime, timezone

import MetaTrader5 as mt5
import pandas as pd

import config
import connector
import executor
import execution_log
import params
import risk
from clean import STEP_MIN
from data import TF_MAP
from live import SIGNAL_TEXT, append_log, compute_latest, last_logged_time, market_is_open
from signals import apply_settings, load_bundle, signal_log_path

TRADE_LOG = config.LOG_DIR / "trades.csv"
TRADE_COLS = ["time_utc", "bar_time_utc", "signal", "action", "reason", "price", "sl", "tp",
              "volume", "ticket", "retcode", "comment"]


def log_trade(row: dict) -> None:
    config.LOG_DIR.mkdir(exist_ok=True)
    new_file = not TRADE_LOG.exists()
    row["time_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with open(TRADE_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=TRADE_COLS)
        if new_file:
            w.writeheader()
        w.writerow(row)


STATE_PATH = config.LOG_DIR / "bot_state.json"


def load_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(state: dict) -> None:
    """Write state atomically (temporary file, then rename)."""
    config.LOG_DIR.mkdir(exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    tmp.replace(STATE_PATH)


def bar_tag(bar_time) -> str:
    """Return the 12-character ASCII order comment for a bar, e.g. xb2612030955."""
    return "xb" + pd.Timestamp(bar_time).strftime("%y%m%d%H%M")


def bar_end(bar_time):
    """Return (bar close as server-time epoch, bar close as UTC timestamp)."""
    end = pd.Timestamp(bar_time) + pd.Timedelta(minutes=STEP_MIN[config.TIMEFRAME])
    epoch = int((end - pd.Timestamp("1970-01-01")).total_seconds()) + params.SERVER_UTC_OFFSET_HOURS * 3600
    return epoch, end


def handle_signal(res: dict, send: bool, state: dict) -> None:
    """Act on one bar's signal without duplicating orders.

    Skips processed or stale bars, asks MT5 for an existing entry, and writes 'pending' before sending.
    """
    sym = config.SYMBOL
    side = "BUY" if res["signal"] == 1 else "SELL"
    bar = pd.Timestamp(res["bar_time_utc"])
    tag = bar_tag(bar)
    st = state.setdefault("send" if send else "dry", {})
    row = dict(bar_time_utc=res["bar_time_utc"], signal=res["signal"])

    def finish(action: str, reason: str, **extra) -> None:
        log_trade({**row, "action": action, "reason": reason, **{k: v for k, v in extra.items() if k in TRADE_COLS}})
        execution_log.append({**row, "event": action, "skip_reason": reason if action == "SKIP" else "",
                              "comment": extra.get("comment", ""), **extra})
        st.pop("pending_bar", None)
        st.update(last_bar=str(bar), last_action=action, updated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
        save_state(state)

    if st.get("last_bar") and bar <= pd.Timestamp(st["last_bar"]):
        print(f"   -> SKIP: bar {bar} already processed ({st.get('last_action')})")
        return
    end_epoch, end_ts = bar_end(bar)
    delay = (datetime.now(timezone.utc).replace(tzinfo=None) - end_ts.to_pydatetime()).total_seconds()
    if delay > params.MAX_ENTRY_DELAY_SEC:
        finish("SKIP", f"stale signal ({delay:.0f}s after bar close; restarted mid-bar?)")
        print(f"   -> SKIP {side}: stale ({delay:.0f}s after bar close)")
        return
    ok, reason = risk.check_new_entry(sym)
    if not ok:
        finish("SKIP", reason)
        print(f"   -> SKIP {side}: {reason}")
        return
    if not send:
        finish("DRY", f"would {side} with --send")
        print(f"   -> DRY-RUN: would {side}, SL/TP = {params.SL_ATR}/{params.TP_ATR} ATR ({res['atr']:.2f})")
        return
    dup = executor.find_entries_for_bar(sym, tag, end_epoch, STEP_MIN[config.TIMEFRAME] * 60)
    if dup:
        finish("SKIP", f"MT5 already has an order for this bar (ticket {dup})")
        print(f"   -> SKIP: MT5 already has an order for this bar (ticket {dup})")
        return
    st["pending_bar"] = str(bar)
    save_state(state)                                        # persist before sending
    r = executor.open_position(sym, res["signal"], res["atr"], comment=tag)
    if r["ok"]:
        finish("OPEN", side, price=r["price"], sl=r["sl"], tp=r["tp"], volume=r["volume"], ticket=r["ticket"], retcode=r["retcode"],
               fill_price=r["price"], requested_price=r["requested_price"], bid=r["bid"], ask=r["ask"], latency_ms=r["latency_ms"])
        print(f"   -> OPENED {side} {r['volume']} lot @ {r['price']} | SL {r['sl']} | TP {r['tp']} | ticket {r['ticket']}")
    else:
        finish("FAIL", side, retcode=r["retcode"], comment=r["comment"], requested_price=r.get("requested_price"),
               bid=r.get("bid"), ask=r.get("ask"), latency_ms=r.get("latency_ms"))
        print(f"   -> FAILED to open {side}: retcode={r['retcode']} {r['comment']}")


def main() -> None:
    """Run the loop until interrupted, killed or --max-bars is reached."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--send", action="store_true", help="send orders to the demo account (default: dry run)")
    ap.add_argument("--poll", type=float, default=params.LIVE_POLL_SEC)
    ap.add_argument("--max-bars", type=int, default=0, help="stop after N bars (0 = run until stopped)")
    args = ap.parse_args()

    model, meta = load_bundle()
    apply_settings(meta)
    log_path = signal_log_path(meta)
    connector.connect()
    connector.ensure_symbol(config.SYMBOL)
    acc = executor.assert_demo()
    tf = TF_MAP[config.TIMEFRAME]
    state = load_state()
    prev = state.get("send" if args.send else "dry", {})
    if prev.get("last_bar"):
        print(f"Previous state: last processed bar {prev['last_bar']} ({prev.get('last_action')})")
    mode = "SENDING DEMO ORDERS" if args.send else "DRY-RUN (no orders)"
    print(f"BOT {config.SYMBOL} {config.TIMEFRAME} | demo account {acc.login} | mode: {mode}")
    print(meta["note"])
    print(f"Threshold={meta['thr']} rmin={meta['rmin']} horizon={params.HORIZON_BARS} | max positions {params.MAX_OPEN_POSITIONS} | daily loss limit {params.MAX_DAILY_LOSS_USD} USD | "
          f"emergency stop: create {params.KILL_FILE}")

    last_seen, errors, n_done, warned_closed = None, 0, 0, False
    try:
        while True:
            try:
                if risk.kill_switch_active():
                    print("KILL SWITCH: STOP.txt found, stopping.")
                    break
                if not market_is_open(config.SYMBOL):
                    if not warned_closed:
                        print("Market looks closed (stale tick). Waiting...")
                        warned_closed = True
                    time.sleep(30)
                    continue
                warned_closed = False

                if args.send:
                    executor.close_if_expired(config.SYMBOL)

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
                    if res["signal"] != 0:
                        handle_signal(res, args.send, state)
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
        print("\nCtrl+C received.")
    finally:
        if args.send and params.CLOSE_ON_EXIT:
            try:
                n = executor.close_all(config.SYMBOL, "bot exit")
                print(f"Closed {n} bot positions on exit.")
            except Exception as e:
                print(f"COULD NOT close positions on exit ({e}). CHECK MT5 AND CLOSE MANUALLY IF NEEDED.")
        connector.shutdown()


if __name__ == "__main__":
    main()
