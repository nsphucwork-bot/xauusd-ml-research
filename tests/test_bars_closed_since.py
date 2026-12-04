import numpy as np
import pandas as pd

import params
from backtest import run_backtest
from signals import bars_closed_since

TF = 3600


def epoch(ts):
    return int(pd.Timestamp(ts).value // 10 ** 9)


def test_forming_bar_is_not_counted():
    opens = [0, 3600, 7200]
    assert bars_closed_since(100, opens, TF, now_epoch=7200 + 10) == 2          # bar 7200 is still forming
    assert bars_closed_since(100, opens, TF, now_epoch=7200 + TF) == 3


def test_bars_before_the_entry_bar_are_not_counted():
    assert bars_closed_since(3700, [0, 3600, 7200], TF, now_epoch=10800) == 2


def test_a_break_adds_no_bars():
    opens = [epoch("2026-01-02 20:00"), epoch("2026-01-02 21:00"), epoch("2026-01-05 00:00"), epoch("2026-01-05 01:00")]
    now = epoch("2026-01-05 02:00")
    assert bars_closed_since(epoch("2026-01-02 20:05"), opens, TF, now) == 4      # clock time elapsed is 54 hours


def test_live_rule_closes_on_the_same_bar_as_the_backtest():
    """Backtest time exit is the close of bar p+HORIZON_BARS; the live count reaches HORIZON_BARS exactly then."""
    n_h = params.HORIZON_BARS
    t0 = pd.Timestamp("2026-01-02 12:00")
    times = list(pd.date_range(t0, periods=5, freq="1h"))
    times += list(pd.date_range(times[-1] + pd.Timedelta(hours=48), periods=40, freq="1h"))    # weekend inside the window
    n = len(times)
    d = pd.DataFrame({"time": times, "open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0, "spread": 0,
                      "gap_before": False})
    d.loc[5, "gap_before"] = True
    sig = pd.DataFrame({"time": [times[2]], "signal": [1], "atr": [50.0]})        # barriers far away: time exit
    trade = run_backtest(d, sig, 0.0, causal=True).iloc[0]
    exit_idx = int(np.flatnonzero(d["time"].values == trade["exit_time"])[0])
    assert exit_idx == 2 + n_h
    opens = [epoch(t) for t in times]
    entry = epoch(trade["entry_time"]) + 30                                       # filled 30 s after the bar opens
    close_of_exit_bar = opens[exit_idx] + TF
    assert bars_closed_since(entry, opens, TF, close_of_exit_bar) == n_h
    assert bars_closed_since(entry, opens, TF, close_of_exit_bar - 1) == n_h - 1
    assert (close_of_exit_bar - entry) / 3600 > n_h + 40                          # clock time is far longer than 12 hours
