import numpy as np
import pandas as pd
import pytest

import params
from backtest import run_backtest
from gap_guard import entry_allowed


def test_lookback_zero_allows_every_bar():
    assert entry_allowed(np.array([False, True, False, True]), 0).all()


def test_bars_after_a_break_are_refused_for_the_lookback_window():
    g = np.zeros(10, dtype=bool)
    g[5] = True
    assert list(entry_allowed(g, 3)) == [True] * 5 + [False] * 3 + [True] * 2


@pytest.mark.parametrize("seed", range(5))
def test_decision_at_t_does_not_depend_on_later_bars(seed):
    """Property: truncating or rewriting every bar after t leaves the decision at t unchanged."""
    rng = np.random.default_rng(seed)
    g = rng.random(300) < 0.05
    full = entry_allowed(g, 12)
    for t in rng.integers(0, 300, 40):
        future_changed = g.copy()
        future_changed[t + 1:] = rng.random(len(g) - t - 1) < 0.5
        assert entry_allowed(g[: t + 1], 12)[t] == full[t] == entry_allowed(future_changed, 12)[t]


def frame(n_before=10, gap_hours=48, n_after=30, price_after=100.0):
    """Hourly bars with one weekend-sized break after bar n_before - 1; bars after the break open at price_after."""
    t0 = pd.Timestamp("2026-01-02 12:00")
    times = list(pd.date_range(t0, periods=n_before, freq="1h"))
    times += list(pd.date_range(times[-1] + pd.Timedelta(hours=gap_hours), periods=n_after, freq="1h"))
    n = len(times)
    o = np.full(n, 100.0); o[n_before:] = price_after
    d = pd.DataFrame({"time": times, "open": o, "high": o + 0.1, "low": o - 0.1, "close": o, "spread": 0,
                      "gap_before": False})
    d.loc[n_before, "gap_before"] = True
    return d


def signal(d, i, side=1):
    return pd.DataFrame({"time": [d["time"].iloc[i]], "signal": [side], "atr": [1.0 / params.SL_ATR]})


def test_causal_rule_holds_through_a_break_and_fills_the_stop_at_the_next_open():
    d = frame(price_after=90.0)
    t = run_backtest(d, signal(d, 3), 0.0, causal=True)
    assert len(t) == 1
    assert t["reason"].iloc[0] == "SL" and np.isclose(t["exit"].iloc[0], 90.0)
    assert t["exit_time"].iloc[0] == d["time"].iloc[10]               # first bar after the break


def test_v21_rule_skips_the_same_signal_because_it_looks_past_the_entry():
    d = frame(price_after=90.0)
    assert len(run_backtest(d, signal(d, 3), 0.0)) == 0


def test_signal_on_the_last_bar_before_a_break_is_not_filled():
    d = frame()
    assert len(run_backtest(d, signal(d, 9), 0.0, causal=True)) == 0


def test_lookback_guard_refuses_entries_just_after_a_break():
    d = frame()
    assert len(run_backtest(d, signal(d, 11), 0.0, causal=True, lookback=3)) == 0
    assert len(run_backtest(d, signal(d, 11), 0.0, causal=True, lookback=0)) == 1


def test_trade_does_not_depend_on_bars_after_its_exit():
    """Rewriting bars after the exit must not change an existing trade (no information from later bars)."""
    d = frame()
    a = run_backtest(d, signal(d, 12), 0.0, causal=True)
    e = d.copy()
    e.loc[d.index > 12 + params.HORIZON_BARS + 1, ["open", "high", "low", "close"]] = 50.0
    b = run_backtest(e, signal(e, 12), 0.0, causal=True)
    pd.testing.assert_frame_equal(a, b)
