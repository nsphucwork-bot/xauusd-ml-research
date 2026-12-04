# PLAN v2.1: Research Integrity Release

Written on 2026-12-04, before the 20-seed ensemble was run.

## Status of the evidence

v2.1 is a **re-analysis, not a new out-of-sample test**. The test period was already examined in v1 and v2.
Exploratory runs made before this plan also looked at the test period: LightGBM with seeds 42 and 1-10 (M5/12),
a trial Bid/Ask engine, a Long/Short split of H1/24 LogReg, and a v1/v2 gap-filter comparison.
A genuinely new test requires data that none of these runs has seen.

## Scope

In scope: reproducibility, execution accuracy, directional decomposition, controlled gap-filter comparison,
code consistency. Out of scope: new data sources, new indicators, tick data, forward Demo runs, hyperparameter tuning.

## Fixed rules

* Primary LightGBM model: mean predicted probability of 20 deterministic models, seeds 0-19, each early-stopped
  on validation. Threshold and volatility filter are selected once, on validation, from the averaged probabilities.
  The same rule applies inside every walk-forward window. No single seed is selected.
* Candidate selection: highest t-statistic of net PnL per trade on validation, minimum 20 validation trades.
  Sensitivity at 50 and 100 trades is reported.
* Data splits, features, labels, hyperparameters and grids are unchanged from v2.

## Questions and decision rules

| # | Question | Reported | Claim allowed only if |
| - | - | - | - |
| 1 | Is there a net trading edge? | net PnL per trade, block-bootstrap CI, permutation p (raw and Bonferroni) | CI lower bound > 0 and adjusted p < 0.05 |
| 2 | Can direction be predicted? | direction AUC with block-bootstrap CI | CI lies above 0.5 |
| 3 | Does the model add to the hour-of-day cycle? | volatility AUC against HourLookup | descriptive only |
| 4 | Does H1/24 LogReg show directional skill? | Long/Short split, Buy-and-Hold, Always-Long, Always-Short, 1,000 count-preserving direction permutations | net result above the 95th percentile of the permutations |
| 5 | What did the gap filter change? | H1/12 and M5/12, only GAP_MIN_HOURS changed (0.0 vs 3.0), own and common test rows | descriptive only |

## Order of work (one commit per step)

0. Plan and repository setup
1. Deterministic LightGBM, run manifest, seed sweep, ensemble (old execution engine)
2. Behaviour-preserving cleanup
3. Bid/Ask execution engine and bot parity
4. Directional decomposition
5. Controlled v1/v2 comparison
6. README and research log
