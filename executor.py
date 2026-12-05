"""MT5 order execution (demo accounts only), position queries and daily statistics."""
import time
from datetime import datetime, timedelta

import MetaTrader5 as mt5

import params
from clean import STEP_MIN
import config
from data import TF_MAP
from signals import bars_closed_since


def assert_demo():
    """Raise unless connected to a demo account with algo trading enabled."""
    acc = mt5.account_info()
    if acc is None:
        raise RuntimeError("Cannot read account information")
    if acc.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        raise RuntimeError("STOP: this is NOT a demo account. The bot runs on demo only.")
    if not mt5.terminal_info().trade_allowed:
        raise RuntimeError("Algo Trading is OFF: enable the 'Algo Trading' button in the MT5 toolbar")
    if not acc.trade_allowed:
        raise RuntimeError("This account is not allowed to trade")
    return acc


def pick_filling(info) -> int:
    """Return a filling mode the broker accepts."""
    if info.filling_mode & mt5.SYMBOL_FILLING_IOC:
        return mt5.ORDER_FILLING_IOC
    if info.filling_mode & mt5.SYMBOL_FILLING_FOK:
        return mt5.ORDER_FILLING_FOK
    return mt5.ORDER_FILLING_RETURN


def trade_volume(info) -> float:
    v = params.TRADE_VOLUME or info.volume_min
    v = round(round(v / info.volume_step) * info.volume_step, 8)
    return max(info.volume_min, min(v, info.volume_max))


def my_positions(symbol: str) -> list:
    return [p for p in (mt5.positions_get(symbol=symbol) or ()) if p.magic == params.MAGIC]


def server_now(symbol: str):
    t = mt5.symbol_info_tick(symbol)
    return t.time if t else None


def today_stats(symbol: str):
    """Return (today's PnL including open positions, entries today); the day follows server time."""
    now_s = server_now(symbol)
    day_start = now_s - now_s % 86400
    deals = mt5.history_deals_get(datetime.now() - timedelta(days=4), datetime.now() + timedelta(days=2)) or ()
    pnl, entries = 0.0, 0
    for d in deals:
        if d.magic != params.MAGIC or d.symbol != symbol or d.time < day_start:
            continue
        pnl += d.profit + d.commission + d.swap + getattr(d, "fee", 0.0)
        if d.entry == mt5.DEAL_ENTRY_IN:
            entries += 1
    pnl += sum(p.profit for p in my_positions(symbol))
    return pnl, entries


def _fail(stage, res=None):
    if res is None:
        return dict(ok=False, retcode=None, comment=f"{stage}: {mt5.last_error()}")
    return dict(ok=False, retcode=res.retcode, comment=f"{stage}: {res.comment}")


def open_position(symbol: str, signal: int, atr: float, comment: str = "xau-bot") -> dict:
    """Send a market order (+1 buy, -1 sell) with ATR-based SL/TP around the fill price."""
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    spread = tick.ask - tick.bid
    min_dist = (info.trade_stops_level + 10) * info.point + spread   # broker minimum stop distance
    sl_d = max(params.SL_ATR * atr, min_dist)
    tp_d = max(params.TP_ATR * atr, min_dist)
    if signal == 1:
        otype, price = mt5.ORDER_TYPE_BUY, tick.ask
        sl, tp = price - sl_d, price + tp_d
    else:
        otype, price = mt5.ORDER_TYPE_SELL, tick.bid
        sl, tp = price + sl_d, price - tp_d
    req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": symbol, "volume": trade_volume(info),
           "type": otype, "price": price, "sl": round(sl, info.digits), "tp": round(tp, info.digits),
           "deviation": params.DEVIATION_POINTS, "magic": params.MAGIC, "comment": comment,   # ASCII, at most 31 characters
           "type_time": mt5.ORDER_TIME_GTC, "type_filling": pick_filling(info)}
    seen = dict(requested_price=price, bid=tick.bid, ask=tick.ask)      # for the Stage 1 execution log
    chk = mt5.order_check(req)
    if chk is None or chk.retcode not in (0, mt5.TRADE_RETCODE_DONE):
        return {**_fail("order_check", chk), **seen}
    t0 = time.perf_counter()
    res = mt5.order_send(req)
    latency_ms = 1000 * (time.perf_counter() - t0)
    if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
        return {**_fail("order_send", res), **seen, "latency_ms": latency_ms}
    return dict(ok=True, retcode=res.retcode, comment="ok", price=res.price, sl=req["sl"],
                tp=req["tp"], volume=req["volume"], ticket=res.order, latency_ms=latency_ms, **seen)


def close_position(pos, reason: str = "") -> dict:
    info = mt5.symbol_info(pos.symbol)
    tick = mt5.symbol_info_tick(pos.symbol)
    is_buy = pos.type == mt5.POSITION_TYPE_BUY
    req = {"action": mt5.TRADE_ACTION_DEAL, "symbol": pos.symbol, "volume": pos.volume,
           "type": mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY,
           "position": pos.ticket, "price": tick.bid if is_buy else tick.ask,
           "deviation": params.DEVIATION_POINTS, "magic": params.MAGIC, "comment": "xau-bot close",
           "type_time": mt5.ORDER_TIME_GTC, "type_filling": pick_filling(info)}
    res = mt5.order_send(req)
    if res is None or res.retcode != mt5.TRADE_RETCODE_DONE:
        return _fail(f"close {pos.ticket}", res)
    print(f"Closed position {pos.ticket} ({reason})")
    return dict(ok=True, retcode=res.retcode, comment=reason)


def close_all(symbol: str, reason: str = "close all") -> int:
    n = 0
    for p in my_positions(symbol):
        if close_position(p, reason)["ok"]:
            n += 1
    return n


def close_if_expired(symbol: str) -> int:
    """Close positions once HORIZON_BARS bars have closed since entry, as in the backtest (bars, not clock time)."""
    tf = TF_MAP[config.TIMEFRAME]
    tf_seconds = STEP_MIN[config.TIMEFRAME] * 60
    now_s = server_now(symbol)
    rates = mt5.copy_rates_from_pos(symbol, tf, 0, params.HORIZON_BARS + 3)    # includes the forming bar
    if now_s is None or rates is None or len(rates) == 0:
        return 0
    opens = [int(t) for t in rates["time"]]
    n = 0
    for p in my_positions(symbol):
        if bars_closed_since(p.time, opens, tf_seconds, now_s) >= params.HORIZON_BARS \
                and close_position(p, "holding period expired")["ok"]:
            n += 1
    return n


def find_entries_for_bar(symbol: str, tag: str, bar_end_epoch: int, window_sec: int) -> list:
    """Return tickets already opened for this bar, matched by comment tag or entry time (duplicate guard)."""
    lo, hi = bar_end_epoch - 5, bar_end_epoch + window_sec
    found = []
    for p in my_positions(symbol):
        if str(p.comment).startswith(tag) or lo <= p.time <= hi:
            found.append(int(p.ticket))
    deals = mt5.history_deals_get(datetime.now() - timedelta(days=4), datetime.now() + timedelta(days=2)) or ()
    for d in deals:
        if d.magic == params.MAGIC and d.symbol == symbol and d.entry == mt5.DEAL_ENTRY_IN \
                and (str(d.comment).startswith(tag) or lo <= d.time <= hi):
            found.append(int(d.position_id))
    return sorted(set(found))
