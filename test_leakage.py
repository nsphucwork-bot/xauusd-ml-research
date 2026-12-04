"""Check that features at bar t do not change when all data after t is removed.

pytest runs it on synthetic bars, and on the MT5 export when data/ holds one; python test_leakage.py runs the latter.
"""
import numpy as np
import pandas as pd
import pytest

import config
from clean import load_raw, clean
from features import build_features, FEATURE_COLS


def leaks(df: pd.DataFrame, n_checks: int = 25) -> list:
    """Return (bar, columns) pairs where truncated and full-history features differ."""
    full = build_features(df)
    rng = np.random.default_rng(0)
    found = []
    for t in rng.integers(300, len(df) - 1, n_checks):
        part = build_features(df.iloc[: t + 1])
        a = part.iloc[-1][FEATURE_COLS].astype(float).values
        b = full.iloc[t][FEATURE_COLS].astype(float).values
        same = np.isclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-12)
        if not same.all():
            found.append((int(t), [FEATURE_COLS[i] for i in np.flatnonzero(~same)]))
    return found


def synthetic_bars(n: int = 1500) -> pd.DataFrame:
    """Return random-walk M5 bars."""
    rng = np.random.default_rng(1)
    close = 4000 + np.cumsum(rng.normal(0, 1.0, n))
    open_ = np.r_[4000, close[:-1]]
    return pd.DataFrame({"time": pd.date_range("2026-01-05", periods=n, freq="5min"), "open": open_,
                         "high": np.maximum(open_, close) + rng.uniform(0.1, 1.0, n),
                         "low": np.minimum(open_, close) - rng.uniform(0.1, 1.0, n),
                         "close": close, "tick_volume": rng.integers(50, 500, n), "spread": 250})


def test_features_use_no_future_bars():
    assert leaks(synthetic_bars()) == []


def test_features_use_no_future_bars_on_the_mt5_export():
    if not (config.DATA_DIR / f"{config.SYMBOL}_{config.TIMEFRAME}.parquet").exists():
        pytest.skip("no MT5 export in data/")
    assert leaks(clean(load_raw())) == []


def main() -> None:
    """Print the result for the MT5 export."""
    found = leaks(clean(load_raw()))
    for t, columns in found:
        print(f"LEAK at bar {t}: {columns}")
    print("RESULT: OK, no leakage found" if not found else f"RESULT: leakage at {len(found)} bars!")


if __name__ == "__main__":
    main()
