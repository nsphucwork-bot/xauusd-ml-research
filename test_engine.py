import numpy as np
import pandas as pd
import pytest

import params
from backtest import run_backtest, simulate_trade


def run(side, high, low, spread=0.3, open_=100.0):
    """One-bar trade on a signal at bar 0 with 1.0 USD stop and target."""
    o = np.array([100.0, open_]); h = np.array([100.0, high]); l = np.array([100.0, low])
    c = np.array([100.0, 100.0]); sp = np.full(2, spread)
    return simulate_trade(o, h, l, c, sp, 0, 1, side, 1.0, 1.0)


def test_long_stop_is_measured_from_ask_entry_on_bid():
    price, _, why = run(1, 100.1, 99.3)                 # entry 100.3, stop 99.3 on Bid
    assert why == "SL" and np.isclose(price, 99.3)
    assert run(1, 100.1, 99.31)[2] == "time"


def test_long_target_needs_bid_to_cover_the_spread():
    assert run(1, 101.29, 99.9)[2] == "time"            # target 101.3
    assert run(1, 101.3, 99.9)[2] == "TP"


def test_short_stop_triggers_on_ask():
    price, _, why = run(-1, 100.7, 99.9)                # Ask high 101.0
    assert why == "SL" and np.isclose(price, 101.0)


def test_short_target_needs_ask():
    assert run(-1, 100.1, 99.0)[2] == "time"            # Ask low 99.3, target 99.0
    assert run(-1, 100.1, 98.7)[2] == "TP"


@pytest.mark.parametrize("side,exit_price", [(1, 100.0), (-1, 100.3)])
def test_time_exit_uses_the_opposite_quote(side, exit_price):
    price, i, why = run(side, 100.1, 99.9)
    assert (i, why) == (1, "time") and np.isclose(price, exit_price)


@pytest.mark.parametrize("side", [1, -1])
def test_stop_wins_when_both_barriers_are_inside_one_bar(side):
    assert run(side, 103.0, 97.0)[2] == "SL"


@pytest.mark.parametrize("side,open_,reason,expected", [
    (1, 98.0, "SL", 98.0), (1, 103.0, "TP", 103.0),
    (-1, 102.0, "SL", 102.3), (-1, 97.0, "TP", 97.3)])
def test_gaps_through_a_barrier_fill_at_the_open(side, open_, reason, expected):
    o = np.array([100.0, 100.0, open_]); h = np.array([100.0, 100.1, open_]); l = np.array([100.0, 99.9, open_])
    price, i, why = simulate_trade(o, h, l, o.copy(), np.full(3, 0.3), 0, 2, side, 1.0, 1.0)
    assert (i, why) == (2, reason) and np.isclose(price, expected)


def bars(n=params.HORIZON_BARS + 2):
    """Flat Bid bars whose last close is 0.5 higher, with a spread that widens at the exit."""
    d = pd.DataFrame({"time": pd.date_range("2026-01-05", periods=n, freq="5min"), "open": 100.0,
                      "high": 100.5, "low": 99.8, "close": 100.0, "spread": 200, "gap_before": False})
    d.loc[params.HORIZON_BARS, "close"] = 100.5
    d.loc[params.HORIZON_BARS, "spread"] = 400
    return d


def one_trade(side, cost, **kw):
    d = bars()
    sig = pd.DataFrame({"time": d["time"].iloc[:1], "signal": [side], "atr": [5.0]})
    return run_backtest(d, sig, cost, **kw).iloc[0]


@pytest.mark.parametrize("side,pnl,cost", [(1, 100.5 - 100.2 - 0.05, 0.25), (-1, 100.0 - 100.9 - 0.05, 0.45)])
def test_spread_is_charged_exactly_once(side, pnl, cost):
    t = one_trade(side, None)
    assert np.isclose(t["pnl"], pnl) and np.isclose(t["cost"], cost)
    assert np.isclose(t["pnl"] + t["cost"], side * 0.5)             # Bid-to-Bid move


def test_slippage_override_shifts_pnl_only():
    base, high = one_trade(1, None), one_trade(1, None, slippage=0.10)
    assert np.isclose(base["pnl"] - high["pnl"], 0.05) and base["exit"] == high["exit"]


@pytest.mark.parametrize("side", [1, -1])
def test_numeric_cost_ignores_the_spread(side):
    t = one_trade(side, 0.0)
    assert t["entry"] == 100.0 and np.isclose(t["pnl"], side * 0.5) and t["cost"] == 0.0
