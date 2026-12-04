"""Bar-based Bid/Ask backtest with one open position: enter at the next open, exit on SL/TP or after the horizon."""
import numpy as np
import pandas as pd
import params
from gap_guard import entry_allowed

TRADE_COLS = ["entry_time", "exit_time", "dir", "entry", "exit", "pnl", "reason", "cost"]


def simulate_trade(o, h, l, c, sp, p, end, side, sl_dist, tp_dist):
    """Return (exit_price, exit_index, reason) for a signal on bar p; OHLC are Bid, sp is spread in USD/oz."""
    entry = o[p + 1] + (sp[p + 1] if side == 1 else 0.0)      # buy at Ask, sell at Bid
    stop, target = entry - side * sl_dist, entry + side * tp_dist
    for j in range(p + 1, end + 1):
        add = 0.0 if side == 1 else sp[j]                     # a short is closed at Ask
        op, hi, lo = o[j] + add, h[j] + add, l[j] + add
        adverse, favorable = (lo, hi) if side == 1 else (hi, lo)
        if side * (adverse - stop) <= 0:                      # SL first if both are hit
            return (min if side == 1 else max)(stop, op), j, "SL"
        if side * (favorable - target) >= 0:
            return (max if side == 1 else min)(target, op), j, "TP"
    return c[end] + (0.0 if side == 1 else sp[end]), end, "time"


def run_backtest(df: pd.DataFrame, sig: pd.DataFrame, cost, slippage=None, bid_only=False,
                 causal=False, lookback=0) -> pd.DataFrame:
    """Return one row per trade from cleaned Bid bars and a (time, signal, atr) frame.

    cost None: Bid/Ask execution with the per-bar spread, minus slippage (default SLIPPAGE_ROUND_TRIP) once per trade.
    cost number: trade on Bid prices and subtract that fixed USD/oz per trade (0.0 gives gross PnL).
    bid_only: the v2 convention (Bid triggers, spread subtracted afterwards), kept for engine_comparison.py.
    causal: v2.2 gap rule. A signal is never dropped because of a break after its bar; positions are held through breaks.
    Only gap_guard.entry_allowed(gap_before, lookback) may refuse an entry, using bars up to the signal bar, and a signal on the
    last bar before a break is not filled because the next bar does not follow it (the market was closed at the decision).
    causal=False keeps the v2.1 rule, which skips trades whose holding window crosses a break (information from after entry).
    """
    n_h = params.HORIZON_BARS
    dynamic = cost is None
    zeros = np.zeros(len(df))
    if dynamic:
        if "spread" not in df.columns:
            raise ValueError("Dynamic cost needs a spread column")
        sp = np.maximum(df["spread"].values.astype(float), params.SPREAD_FLOOR_POINTS) * params.POINT
        slip = params.SLIPPAGE_ROUND_TRIP if slippage is None else slippage
    else:
        sp, slip = zeros, cost
    path_sp = zeros if bid_only else sp                      # spread seen by entry, SL, TP and exit prices
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    gap = df["gap_before"].values
    allowed = entry_allowed(gap, lookback) if causal else None
    times = df["time"].values
    step = np.median(np.diff(times)) if causal and len(times) > 1 else None
    idx = pd.Index(df["time"]).get_indexer(sig["time"])
    trades, next_free = [], 0
    for p, s, a in zip(idx, sig["signal"].values, sig["atr"].values):
        if s == 0 or p < 0 or p < next_free:
            continue
        end = p + n_h
        if end >= len(df):
            continue                                          # window not complete yet
        if causal:
            if not allowed[p] or times[p + 1] - times[p] > step:
                continue                                      # guard, or market closed at the decision (no next bar)
        elif gap[p + 1: end + 1].any():
            continue                                          # v2.1 rule: looks past the entry
        exit_price, exit_i, reason = simulate_trade(o, h, l, c, path_sp, p, end, s,
                                                    params.SL_ATR * a, params.TP_ATR * a)
        entry = o[p + 1] + (path_sp[p + 1] if s == 1 else 0.0)
        spread_paid = sp[p + 1] if s == 1 else sp[exit_i]
        c_trade = spread_paid + slip                          # reported so that gross = pnl + cost
        pnl = s * (exit_price - entry) - (c_trade if bid_only else slip)
        trades.append((times[p + 1], times[exit_i], int(s), entry, exit_price, pnl, reason, c_trade))
        next_free = exit_i
    out = pd.DataFrame(trades, columns=TRADE_COLS)
    out["entry_time"] = pd.to_datetime(out["entry_time"])
    out["exit_time"] = pd.to_datetime(out["exit_time"])
    return out


def metrics(trades: pd.DataFrame, initial_capital: float = 0.0) -> dict:
    """Return trade statistics in USD per ounce.

    Equity starts at initial_capital, and the running peak includes that starting point, so a loss before the
    first new high counts as drawdown. max_dd_pct (share of the running peak) is defined only for initial_capital > 0.
    """
    if len(trades) == 0:
        return dict(trades=0, win_rate=np.nan, profit_factor=np.nan, avg_pnl=np.nan,
                    total_net=0.0, max_dd=0.0, sharpe_d=np.nan, max_dd_pct=np.nan, net_over_maxdd=np.nan)
    pnl = trades["pnl"]
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    curve = np.concatenate([[initial_capital], initial_capital + pnl.cumsum().to_numpy()])
    peak = np.maximum.accumulate(curve)
    drawdown = peak - curve
    max_dd = float(drawdown.max())
    pct = float((drawdown[peak > 0] / peak[peak > 0]).max() * 100) if initial_capital > 0 else np.nan
    daily = pnl.groupby(trades["exit_time"].dt.floor("D")).sum()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0.0)
    sharpe = daily.mean() / daily.std() * np.sqrt(365) if daily.std() > 0 else np.nan
    return dict(trades=len(trades), win_rate=(pnl > 0).mean(),
                profit_factor=wins / losses if losses > 0 else np.inf,
                avg_pnl=pnl.mean(), total_net=pnl.sum(),
                max_dd=max_dd, sharpe_d=sharpe, max_dd_pct=pct,
                net_over_maxdd=float(pnl.sum() / max_dd) if max_dd > 0 else np.nan)
