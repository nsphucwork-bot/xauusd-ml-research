import numpy as np
import pandas as pd

import params
from backtest import run_backtest
from reference_engine import reference_backtest

N_BARS = 150_000
MIN_TRADES = 10_000


def synthetic(seed=11):
    rng = np.random.default_rng(seed)
    n = N_BARS
    close = 2000 + np.cumsum(rng.normal(0, 0.8, n))
    open_ = np.concatenate([[close[0]], close[:-1]]) + rng.normal(0, 0.15, n)
    high = np.maximum(open_, close) + rng.exponential(0.4, n)
    low = np.minimum(open_, close) - rng.exponential(0.4, n)
    spread = rng.integers(10, 60, n)                                   # points
    times = pd.date_range("2025-01-01", periods=n, freq="5min")
    d = pd.DataFrame({"time": times, "open": open_, "high": high, "low": low, "close": close,
                      "spread": spread, "gap_before": False})
    return d


def test_backtest_matches_the_reference_engine_on_random_signals():
    d = synthetic()
    rng = np.random.default_rng(5)
    sig = rng.choice([-1, 0, 1], size=len(d), p=[0.25, 0.5, 0.25])
    atr = np.full(len(d), 1.5)
    s = pd.DataFrame({"time": d["time"], "signal": sig, "atr": atr})
    mine = run_backtest(d, s, None, causal=True)
    sp = np.maximum(d["spread"].to_numpy(float), params.SPREAD_FLOOR_POINTS) * params.POINT
    bid = {k: d[c].to_numpy() for k, c in zip("ohlc", ("open", "high", "low", "close"))}
    ask = {k: v + sp for k, v in bid.items()}
    ref = reference_backtest(d["time"].to_numpy(), bid, ask, sig, atr, params.HORIZON_BARS,
                             params.SL_ATR, params.TP_ATR, params.SLIPPAGE_ROUND_TRIP)
    assert len(ref) >= MIN_TRADES
    assert len(mine) == len(ref)
    r = pd.DataFrame(ref, columns=["entry_time", "exit_time", "dir", "entry", "exit", "pnl", "reason"])
    for col in ("entry_time", "exit_time", "dir", "reason"):
        assert (mine[col].to_numpy() == r[col].to_numpy()).all(), col
    for col in ("entry", "exit", "pnl"):
        assert np.allclose(mine[col].to_numpy(float), r[col].to_numpy(float), atol=1e-9), col
