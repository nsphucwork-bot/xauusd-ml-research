"""Pre-trade risk checks returning (allowed, reason)."""
from datetime import datetime, timezone

import MetaTrader5 as mt5

import config
import executor
import params


def kill_switch_active() -> bool:
    return (config.BASE_DIR / params.KILL_FILE).exists()


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _in_window(now_min: int, a: str, b: str) -> bool:
    lo, hi = _minutes(a), _minutes(b)
    return lo <= now_min < hi if lo <= hi else (now_min >= lo or now_min < hi)


def check_new_entry(symbol: str):
    """Apply kill switch, time windows, spread, position and daily limits."""
    if kill_switch_active():
        return False, "kill switch active"
    now = datetime.now(timezone.utc)
    now_min = now.hour * 60 + now.minute

    for a, b in params.BLACKOUT_UTC:
        if _in_window(now_min, a, b):
            return False, f"inside blackout window {a}-{b} UTC"
    if now.weekday() == 4 and now_min >= _minutes(params.NO_NEW_FRIDAY_AFTER_UTC):
        return False, "late Friday, no new entries"
    for a, b in params.NEWS_BLACKOUTS:
        lo = datetime.strptime(a, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        hi = datetime.strptime(b, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        if lo <= now <= hi:
            return False, f"news blackout ({a}-{b} UTC)"

    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return False, "no tick"
    spread = tick.ask - tick.bid
    if spread > params.MAX_SPREAD_PRICE:
        return False, f"spread too wide ({spread:.2f} > {params.MAX_SPREAD_PRICE})"

    if len(executor.my_positions(symbol)) >= params.MAX_OPEN_POSITIONS:
        return False, "maximum open positions reached"

    pnl, entries = executor.today_stats(symbol)
    if pnl <= -params.MAX_DAILY_LOSS_USD:
        return False, f"daily loss limit reached ({pnl:.2f} USD)"
    if entries >= params.MAX_TRADES_PER_DAY:
        return False, f"daily entry limit reached ({entries})"
    return True, "ok"
