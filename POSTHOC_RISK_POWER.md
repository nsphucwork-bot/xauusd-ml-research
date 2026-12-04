# Post-hoc analysis: risk against a benchmark, and power

**Status: post-hoc and descriptive.** Written after release `v2.1.1`, using only committed files in `results/`. The test window had already been examined many times, so nothing here is new out-of-sample evidence. All figures are produced by `python posthoc_risk_power.py`.

## 1. Risk against the always-short and always-long rules (test window)

USD per ounce, fixed size of one ounce, equity measured on closed trades.

| | Strategy (H1/24 LogReg) | Always short | Always long |
| - | - | - | - |
| Trades | 107 | 192 | 189 |
| Net per trade | +1.852 | +2.540 | −2.994 |
| Total net | +198.2 | +487.7 | −565.9 |
| Maximum drawdown | 235.4 | 198.5 | 650.5 |
| Total net / maximum drawdown | 0.84 | 2.46 | −0.87 |
| Profit factor | 1.17 | 1.24 | 0.78 |
| H1 bars held | 566 | 977 | 977 |
| Share of test bars in a trade | 45.4% | 78.3% | 78.3% |
| Net per bar held | +0.350 | +0.499 | −0.579 |

* The strategy's total net result is smaller than its maximum drawdown.
* Compared with always short, it earned less in total, less per trade and less per bar held, with a larger drawdown despite spending less time in the market.
* Taking the strategy's own 107 entries and forcing every one short gives +288.1 in total (+2.692 per trade), against +198.2 for the strategy.

**What this does not show.** Always short is a hindsight benchmark in a window in which gold fell 15.6%; it is not a recommended rule. Drawdowns ignore movement inside open trades. Each figure comes from a single path and has no uncertainty interval. No capital base, leverage or position-sizing rule is modelled.

## 2. Rough power calculation for a future holdout

**Method.** Normal approximation for the mean net result per trade, two-sided 5% test, 80% power. The standard error (2.436) is backed out of the 95% block-bootstrap interval (−3.001 to +6.550) on 107 trades, giving an effective standard deviation of 25.20 USD/oz per trade. The trade rate is 107 trades over 76.5 days, about 42.5 per month.

The effect sizes below form a grid chosen for illustration. The observed +1.852 is **not** used as the target effect.

| True net effect (USD/oz per trade) | Trades required | Approximate months |
| - | - | - |
| 0.5 | 19,942 | 468.7 |
| 1 | 4,986 | 117.2 |
| 2 | 1,247 | 29.3 |
| 3 | 554 | 13.0 |
| 5 | 200 | 4.7 |

* With 200 trades, the smallest effect detectable with 80% power is about 4.99 USD/oz per trade. This is many times the mean transaction-cost drag of 0.288.
* A floor of 200 trades is therefore adequate only for a large effect. A null result at that sample size would say little about smaller ones.

**Limitations.** The variance and trade rate come from one falling window and one configuration and may not persist. Results in USD per ounce scale with the price level and volatility. Dependence between trades is reflected only through the original block-bootstrap interval. No adjustment for multiple testing is included. A fuller version would resample the per-trade series, which is not stored in `results/`.
