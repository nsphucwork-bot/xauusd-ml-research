"""Causal gap rule: the decision at bar t may use only bars up to and including t.

`gap_before[t]` (from clean.py) is True when the break between bar t-1 and bar t is at least GAP_MIN_HOURS,
so it depends on two past bars only. The backtest and the live path both call entry_allowed() with it.
"""
import numpy as np


def entry_allowed(gap_before, lookback: int) -> np.ndarray:
    """Return a boolean array: True where bar t may open a trade.

    lookback = 0 disables the guard (every bar is allowed). Otherwise bar t is refused when any of the
    `lookback` bars ending at t follows a flagged break. Nothing after bar t is read.
    """
    g = np.asarray(gap_before, dtype=bool)
    if lookback <= 0:
        return np.ones(len(g), dtype=bool)
    c = np.concatenate([[0], np.cumsum(g, dtype=np.int64)])      # c[i] = flags among bars 0..i-1
    t = np.arange(len(g))
    first = np.maximum(t - lookback + 1, 0)
    return (c[t + 1] - c[first]) == 0
