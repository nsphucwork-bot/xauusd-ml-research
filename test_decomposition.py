import numpy as np
import pandas as pd

import directional_decomposition as dd
import experiments as ex
import params


def test_drawdown_window_runs_from_after_the_peak_to_the_trough():
    pnl = [5.0, -2.0, -4.0, 1.0, 10.0, -3.0]
    window = dd.drawdown_window(pnl)
    assert (window.start, window.stop) == (1, 3)
    assert -sum(pnl[window]) == ex.metrics(pd.DataFrame({"pnl": pnl, "exit_time": pd.Timestamp("2026-01-05")}))["max_dd"]


def test_permutations_keep_the_direction_counts():
    direction = np.array([1] * 3 + [-1] * 7)
    pnl = {1: np.ones(10), -1: np.zeros(10)}              # the mean equals the long share
    observed, null = dd.permute(pnl, direction, 200, seed=0)
    assert observed == 0.3 and np.allclose(null, 0.3)


def test_independent_simulation_matches_the_backtest():
    rng = np.random.default_rng(1)
    n = 600
    close = 4000 + np.cumsum(rng.normal(0, 2.0, n))
    open_ = np.r_[4000, close[:-1]]
    df = pd.DataFrame({"time": pd.date_range("2026-01-05", periods=n, freq="h"), "open": open_,
                       "high": np.maximum(open_, close) + 1, "low": np.minimum(open_, close) - 1,
                       "close": close, "spread": 250, "gap_before": False})
    sig = pd.DataFrame({"time": df["time"], "signal": rng.choice([-1, 0, 1], n), "atr": 3.0})
    trades = ex.run_backtest(df, sig, None)
    entries = pd.Index(df["time"]).get_indexer(trades["entry_time"]) - 1
    pnl = dd.outcomes(df, entries, np.full(len(entries), 3.0))
    assert len(trades) > 10 and params.HORIZON_BARS < n
    assert np.allclose(np.where(trades["dir"] == 1, pnl[1], pnl[-1]), trades["pnl"])
