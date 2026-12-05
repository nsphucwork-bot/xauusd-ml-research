import pytest

from power_v2 import effective_sd, required_trades


def test_required_trades_matches_the_normal_approximation():
    assert required_trades(28.6, 3.0) == 714
    assert required_trades(28.6, 5.0) == 257
    assert required_trades(10.0, 10.0, alpha=0.05, power=0.8) == 8          # (2.8016)^2 = 7.85


def test_effective_sd_inverts_the_interval_of_a_mean():
    sd = 12.0
    half = 1.959964 * sd / 100 ** 0.5
    assert effective_sd(2 - half, 2 + half, 100) == pytest.approx(sd, rel=1e-5)
