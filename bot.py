"""Ngày 5: bot đặt lệnh trên tài khoản DEMO, có quản lý rủi ro.
  python bot.py                    -> DRY-RUN: chỉ ghi quyết định, KHÔNG gửi lệnh (chạy cái này trước)
  python bot.py --send             -> gửi lệnh thật lên tài khoản DEMO
  python bot.py --send --max-bars 3  -> chạy thử ngắn
Dừng khẩn cấp: tạo file STOP.txt trong thư mục dự án, hoặc nhấn Ctrl+C."""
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
import params
import risk
from clean import STEP_MIN
from data import TF_MAP
from live import SIGNAL_TEXT, append_log, compute_latest, last_logged_time, market_is_open
from signals import load_bundle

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
    """Ghi nguyên tử (ghi file tạm rồi đổi tên) để không hỏng file nếu bot bị tắt đúng lúc đang ghi."""
    config.LOG_DIR.mkdir(exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    tmp.replace(STATE_PATH)


def bar_tag(bar_time) -> str:
    """Mã nến dùng làm comment của lệnh (ASCII, 12 ký tự), ví dụ xb2612030955."""
    return "xb" + pd.Timestamp(bar_time).strftime("%y%m%d%H%M")


def bar_end(bar_time):
    """(epoch giờ-server lúc nến đóng, Timestamp UTC lúc nến đóng)."""
    end = pd.Timestamp(bar_time) + pd.Timedelta(minutes=STEP_MIN[config.TIMEFRAME])
    epoch = int((end - pd.Timestamp("1970-01-01")).total_seconds()) + params.SERVER_UTC_OFFSET_HOURS * 3600
    return epoch, end


def handle_signal(res: dict, send: bool, state: dict) -> None:
    """Xử lý tín hiệu của một nến, CHỐNG GỬI TRÙNG:
      1) nến đã xử lý theo bot_state.json thì bỏ qua;
      2) tín hiệu quá cũ (bật lại bot giữa nến) thì bỏ qua;
      3) trước khi gửi, hỏi MT5 xem đã có lệnh cho nến này chưa (khớp comment hoặc thời điểm vào lệnh);
      4) ghi trạng thái 'pending' TRƯỚC khi gửi và 'đã xử lý' SAU khi có kết quả."""
    sym = config.SYMBOL
    side = "BUY" if res["signal"] == 1 else "SELL"
    bar = pd.Timestamp(res["bar_time_utc"])
    tag = bar_tag(bar)
    st = state.setdefault("send" if send else "dry", {})
    row = dict(bar_time_utc=res["bar_time_utc"], signal=res["signal"])

    def finish(action: str, reason: str, **extra) -> None:
        log_trade({**row, "action": action, "reason": reason, **{k: v for k, v in extra.items() if k in TRADE_COLS}})
        st.pop("pending_bar", None)
        st.update(last_bar=str(bar), last_action=action, updated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
        save_state(state)

    if st.get("last_bar") and bar <= pd.Timestamp(st["last_bar"]):
        print(f"   -> BỎ QUA: nến {bar} đã được xử lý trước đó ({st.get('last_action')})")
        return
    end_epoch, end_ts = bar_end(bar)
    delay = (datetime.now(timezone.utc).replace(tzinfo=None) - end_ts.to_pydatetime()).total_seconds()
    if delay > params.MAX_ENTRY_DELAY_SEC:
        finish("SKIP", f"tín hiệu quá cũ ({delay:.0f}s sau khi nến đóng; bật lại bot giữa nến?)")
        print(f"   -> BỎ QUA tín hiệu {side}: quá cũ ({delay:.0f}s sau khi nến đóng)")
        return
    ok, reason = risk.check_new_entry(sym)
    if not ok:
        finish("SKIP", reason)
        print(f"   -> BỎ QUA tín hiệu {side}: {reason}")
        return
    if not send:
        finish("DRY", f"sẽ {side} nếu bật --send")
        print(f"   -> DRY-RUN: sẽ {side}, SL/TP = {params.SL_ATR}/{params.TP_ATR} ATR ({res['atr']:.2f})")
        return
    dup = executor.find_entries_for_bar(sym, tag, end_epoch, STEP_MIN[config.TIMEFRAME] * 60)
    if dup:
        finish("SKIP", f"đã có lệnh cho nến này trên MT5 (ticket {dup})")
        print(f"   -> BỎ QUA: MT5 đã có lệnh cho nến này (ticket {dup}), không gửi trùng")
        return
    st["pending_bar"] = str(bar)
    save_state(state)                                        # ghi TRƯỚC khi gửi lệnh
    r = executor.open_position(sym, res["signal"], res["atr"], comment=tag)
    if r["ok"]:
        finish("OPEN", side, price=r["price"], sl=r["sl"], tp=r["tp"], volume=r["volume"], ticket=r["ticket"], retcode=r["retcode"])
        print(f"   -> ĐÃ VÀO {side} {r['volume']} lot @ {r['price']} | SL {r['sl']} | TP {r['tp']} | ticket {r['ticket']}")
    else:
        finish("FAIL", side, retcode=r["retcode"], comment=r["comment"])
        print(f"   -> LỖI khi vào {side}: retcode={r['retcode']} {r['comment']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--send", action="store_true", help="Gửi lệnh thật lên tài khoản DEMO (mặc định: dry-run)")
    ap.add_argument("--poll", type=float, default=params.LIVE_POLL_SEC)
    ap.add_argument("--max-bars", type=int, default=0, help="Dừng sau N nến (0 = chạy mãi)")
    args = ap.parse_args()

    model, meta = load_bundle()
    connector.connect()
    connector.ensure_symbol(config.SYMBOL)
    acc = executor.assert_demo()
    tf = TF_MAP[config.TIMEFRAME]
    state = load_state()
    prev = state.get("send" if args.send else "dry", {})
    if prev.get("last_bar"):
        print(f"Trạng thái trước đó: nến cuối đã xử lý {prev['last_bar']} ({prev.get('last_action')})")
    mode = "GỬI LỆNH DEMO" if args.send else "DRY-RUN (không gửi lệnh)"
    print(f"BOT {config.SYMBOL} {config.TIMEFRAME} | tài khoản demo {acc.login} | chế độ: {mode}")
    print(f"Ngưỡng={meta['thr']} | tối đa {params.MAX_OPEN_POSITIONS} lệnh | lỗ ngày tối đa {params.MAX_DAILY_LOSS_USD} USD | "
          f"dừng khẩn cấp: tạo file {params.KILL_FILE}")

    last_seen, errors, n_done, warned_closed = None, 0, 0, False
    try:
        while True:
            try:
                if risk.kill_switch_active():
                    print("KILL SWITCH: thấy file STOP.txt, dừng bot.")
                    break
                if not market_is_open(config.SYMBOL):
                    if not warned_closed:
                        print("Thị trường có vẻ đang đóng cửa (tick cũ). Chờ...")
                        warned_closed = True
                    time.sleep(30)
                    continue
                warned_closed = False

                if args.send:
                    executor.close_if_expired(config.SYMBOL)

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
                    if res["signal"] != 0:
                        handle_signal(res, args.send, state)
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
        print("\nĐã nhận Ctrl+C.")
    finally:
        if args.send and params.CLOSE_ON_EXIT:
            try:
                n = executor.close_all(config.SYMBOL, "thoát bot")
                print(f"Đã đóng {n} lệnh của bot khi thoát.")
            except Exception as e:
                print(f"KHÔNG đóng được lệnh khi thoát ({e}). HÃY KIỂM TRA TRONG MT5 VÀ ĐÓNG TAY NẾU CẦN.")
        connector.shutdown()


if __name__ == "__main__":
    main()
