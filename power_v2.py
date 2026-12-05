"""Sample size of the v2 holdout from the post-hoc causal-engine trades on the examined test window.

Usage: python power_v2.py   (writes results/power_v2.csv)

The effective standard deviation per trade is backed out of the block-bootstrap interval of the mean, so it includes the
dependence between neighbouring trades. The trade rate comes from the same window. Both are descriptive figures from one
falling-price window and may not persist. Normal approximation, two-sided 5% test, 80% power.
"""
import math
from statistics import NormalDist

import pandas as pd

import evaluate_holdout as eh
import experiments as ex
from signals import predict_probs


def required_trades(sd: float, delta: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Return the smallest n for which a mean of delta is detected with the given power."""
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return math.ceil((z * sd / delta) ** 2)


def effective_sd(lo: float, hi: float, n: int) -> float:
    """Return the per-trade standard deviation implied by a 95% interval of the mean."""
    return (hi - lo) / 2 / NormalDist().inv_cdf(0.975) * math.sqrt(n)


def main() -> None:
    model, meta = eh.source_model()
    original = pd.read_parquet(eh.ORIGINAL)
    with ex.settings(eh.TF, eh.HORIZON):
        df, full = ex.prepare(original, eh.TF, require_label=False)
        _, lab = ex.prepare(original, eh.TF)
        _, _, test = ex.split3(lab, eh.HORIZON)
        start = test["time"].iloc[0]
        _, _, trades, _ = eh.take_sample(df, full, model, meta, start, None, 10 ** 9)
    n = len(trades)
    lo, hi = ex.block_mean_ci(trades["pnl"].to_numpy(), eh.BLOCK, eh.N_BOOT)
    sd_eff, sd_plain = effective_sd(lo, hi, n), trades["pnl"].std(ddof=1)
    months = (df["time"].iloc[-1] - start).days / 30.4375
    rate = n / months
    rows = [{"delta": d, "trades": required_trades(sd_eff, d), "months": required_trades(sd_eff, d) / rate,
             "trades_if_independent": required_trades(sd_plain, d)} for d in (2.0, 3.0, 5.0)]
    out = pd.DataFrame(rows).assign(sd_effective=sd_eff, sd_plain=sd_plain, trades_per_month=rate,
                                    window_trades=n, window_months=months)
    out.to_csv(ex.RES_DIR / "power_v2.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
