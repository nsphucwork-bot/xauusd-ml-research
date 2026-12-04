"""Independent reference simulator built from explicit Bid and Ask series (does not import backtest.py)."""
import numpy as np


def reference_trade(bid, ask, p, end, side, sl, tp):
    """Return (entry_price, exit_price, exit_index, reason) for a signal on bar p; bid and ask are dicts of o/h/l/c arrays.

    A long is bought at the Ask and closed at the Bid, so its stop and target are watched on the Bid; a short is sold at the
    Bid and closed at the Ask, so they are watched on the Ask. The stop is checked first, and a gap through a level fills at the open.
    """
    if side == 1:
        entry = ask["o"][p + 1]
        stop, target = entry - sl, entry + tp
        for j in range(p + 1, end + 1):
            if bid["l"][j] <= stop:
                return entry, min(stop, bid["o"][j]), j, "SL"
            if bid["h"][j] >= target:
                return entry, max(target, bid["o"][j]), j, "TP"
        return entry, bid["c"][end], end, "time"
    entry = bid["o"][p + 1]
    stop, target = entry + sl, entry - tp
    for j in range(p + 1, end + 1):
        if ask["h"][j] >= stop:
            return entry, max(stop, ask["o"][j]), j, "SL"
        if ask["l"][j] <= target:
            return entry, min(target, ask["o"][j]), j, "TP"
    return entry, ask["c"][end], end, "time"


def reference_backtest(times, bid, ask, signals, atr, horizon, sl_atr, tp_atr, slippage):
    """One position at a time; returns a list of (entry_time, exit_time, side, entry, exit, pnl, reason)."""
    out, free = [], 0
    for p in range(len(times) - 1):
        if signals[p] == 0 or p < free or p + horizon >= len(times):
            continue
        entry, exit_, j, why = reference_trade(bid, ask, p, p + horizon, int(signals[p]), sl_atr * atr[p], tp_atr * atr[p])
        pnl = (exit_ - entry if signals[p] == 1 else entry - exit_) - slippage
        out.append((times[p + 1], times[j], int(signals[p]), entry, exit_, pnl, why))
        free = j
    return out
