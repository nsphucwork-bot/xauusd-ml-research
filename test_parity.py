"""The live pipeline (M5 download, resample, clean, features, filter) must reproduce research signals."""
import numpy as np
import pandas as pd
import pytest

import config
import experiments as ex
import params
from features import FEATURE_COLS
from signals import latest_signal, m5_bars_needed, make_signal, predict_probs


class Dummy:
    classes_ = [0, 1, 2]

    def predict_proba(self, X):
        z = np.tanh(X["ret_3"].to_numpy() * 1000)
        return np.column_stack([0.4 - 0.3 * z, np.full(len(X), 0.2), 0.4 + 0.3 * z])


def synthetic_m5(n):
    rng = np.random.default_rng(0)
    close = 4000 + np.cumsum(rng.normal(0, 1.0, n))
    open_ = np.r_[4000, close[:-1]]
    wick = rng.uniform(0.1, 1.0, n)
    return pd.DataFrame({"time": pd.date_range("2026-01-05", periods=n, freq="5min"), "open": open_,
                         "high": np.maximum(open_, close) + wick, "low": np.minimum(open_, close) - wick,
                         "close": close, "tick_volume": rng.integers(50, 500, n),
                         "spread": rng.integers(150, 350, n), "real_volume": 0})


@pytest.mark.parametrize("tf", ["M5", "M15", "H1"])
def test_latest_signal_matches_research(tf):
    meta = {"timeframe": tf, "thr": 0.45, "rmin": 8.0, "features": FEATURE_COLS}
    per_bar = {"M5": 1, "M15": 3, "H1": 12}[tf]
    raw = synthetic_m5((params.LIVE_BARS + 400) * per_bar)
    with ex.settings(tf, 12):
        assert config.TIMEFRAME == tf
        _, data = ex.prepare(raw, tf)
        P = predict_probs(Dummy(), data[FEATURE_COLS])
        sig = make_signal(P, data, meta["thr"], meta["rmin"])
        for row in (len(data) - 40, len(data) - 7, len(data) - 1):
            t = data["time"].iloc[row]
            end = raw["time"].searchsorted(t) + per_bar          # first M5 bar after the signal bar
            window = raw.iloc[max(0, end + 1 - m5_bars_needed(tf)): end + 1]
            live = latest_signal(Dummy(), meta, window)
            assert live["bar_time_utc"] == t and live["signal"] == sig[row]
            assert np.isclose(live["p_long"], P[row, 2], atol=1e-8)
            assert np.isclose(live["atr"], data["atr"].iloc[row], rtol=1e-8)
