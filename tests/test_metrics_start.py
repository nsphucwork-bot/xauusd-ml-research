import numpy as np
import pandas as pd

from backtest import metrics


def trades(pnl):
    t = pd.Timestamp("2026-01-05")
    return pd.DataFrame({"pnl": pnl, "exit_time": [t + pd.Timedelta(days=i) for i in range(len(pnl))]})


def test_loss_before_the_first_high_counts_as_drawdown():
    assert metrics(trades([-5.0, 1.0]))["max_dd"] == 5.0


def test_initial_capital_gives_a_percentage():
    m = metrics(trades([-5.0, 1.0]), initial_capital=100.0)
    assert m["max_dd"] == 5.0 and np.isclose(m["max_dd_pct"], 5.0)


def test_drawdown_after_a_new_high_is_unchanged():
    assert metrics(trades([3.0, -1.0, -1.0, 4.0]))["max_dd"] == 2.0


def test_net_over_maxdd_and_no_drawdown_case():
    assert np.isclose(metrics(trades([3.0, -1.0]))["net_over_maxdd"], 2.0)
    assert np.isnan(metrics(trades([1.0, 2.0]))["net_over_maxdd"])
