"""The permutation test of the holdout uses net results: zero cost gives the gross test, real cost lowers it."""
import numpy as np
import pytest

import experiments as ex
import params
from test_parity import synthetic_m5

ENGINE = {"causal": True, "lookback": 0}


@pytest.fixture(scope="module")
def setup():
    raw = synthetic_m5(12 * 24 * 60)
    with ex.settings("H1", 24):
        df, data = ex.prepare(raw, "H1", require_label=False)
        rng = np.random.default_rng(3)
        sig = rng.choice([-1, 0, 1], size=len(data), p=[0.1, 0.8, 0.1])
        return df, data, sig, raw


def test_net_permutation_equals_gross_when_spread_and_slippage_are_zero(setup, monkeypatch):
    df, data, sig, _ = setup
    flat = df.assign(spread=0)
    monkeypatch.setattr(params, "SLIPPAGE_ROUND_TRIP", 0.0)
    with ex.settings("H1", 24):
        gross = ex.perm_test(flat, data, sig, 20, cost=0.0, **ENGINE)
        net = ex.perm_test(flat, data, sig, 20, cost=ex.DYNAMIC_COST, **ENGINE)
    assert gross[0] == net[0] and np.array_equal(gross[1], net[1]) and gross[2] == net[2]


def test_net_permutation_is_lower_with_the_real_spread_and_default_is_still_gross(setup):
    df, data, sig, _ = setup
    with ex.settings("H1", 24):
        gross = ex.perm_test(df, data, sig, 20, cost=0.0, **ENGINE)
        net = ex.perm_test(df, data, sig, 20, cost=ex.DYNAMIC_COST, **ENGINE)
        legacy = ex.perm_test(df, data, sig, 20)               # v2.1 call: gross, v2.1.1 engine
        legacy_mean = ex.run_backtest(df, ex.frame(data, sig), 0.0)["pnl"].mean()
    assert net[0] < gross[0] and net[1].mean() < gross[1].mean()
    assert legacy[0] == legacy_mean
