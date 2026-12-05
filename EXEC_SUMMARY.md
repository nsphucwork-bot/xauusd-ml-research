# Executive summary: can a machine-learning signal for gold keep a positive expectancy after realistic costs?

**Question.** After losing a personal account in 2023, the author asked whether a machine-learning signal for gold (XAUUSDm, MetaTrader 5) keeps a positive expectancy after realistic transaction costs, and whether the evidence is strong enough to say so. This repository is a research record, not a trading system.

**Data and method.** One export of 100,000 M5 bars (2025-07-08 to 2026-12-03, one broker), aggregated to M15 and H1. Fourteen candidate configurations (timeframes M5, M15 and H1, horizons 6, 12 and 24, LogReg or LightGBM), chronological split 70/15/15 with purge, selection on the validation t-statistic. Trades are simulated at Bid/Ask with the per-bar spread and 0.05 USD/oz slippage; intervals use a block bootstrap and the tests use permutations. Everything is reproducible from the code and a data hash.

**Main findings (test window 2026-09-17 to 2026-12-03, USD/oz per trade).**

| | `v2.1.1` engine | corrected (causal) engine |
| - | - | - |
| Selected configuration | H1/24 LogReg | same model, same thresholds |
| Trades, net per trade | 107, +1.852 | 126, +0.605 |
| 95% interval | −3.001 to +6.550 | −4.419 to +5.575 |
| Always-short rule | 192 trades, +2.540 | 239 trades, +2.358 |
| Validation t-statistic | +0.39 | −0.34 |

1. No configuration shows a net expectancy distinguishable from zero.
2. The result cannot be told apart from directional exposure: gold fell 15.6% over the window and the strategy was mostly short.
3. The forecasts show no demonstrated skill: volatility AUC 0.475 against 0.526 for an hour-of-day lookup, direction AUC 0.514, both intervals include 0.5.
4. The selection is fragile: it changed with the execution model, the seed of LightGBM and the minimum-trade rule.

**What the audit corrected.** A review in December 2026 found that the `v2.1.1` backtest used information from after the entry (a gap filter), which raised the headline from +0.605 to +1.852. Other defects were found and fixed: a walk-forward that overlapped the validation window (the "4 of 5 windows positive" claim is not independent; inside the test window only 2 of 5 are positive), a drawdown that ignored the starting equity, a live exit that used clock time, and a missing reference check. An independent reference engine now reproduces the backtest on 36,579 trades. The old and the new figures are reported side by side in the README, and every step is logged in `RESEARCH_LOG.md`.

**Status of new evidence.** None. The test window was examined many times, so the study cannot provide out-of-sample evidence. A holdout was locked as `v2.1.2` and withdrawn before it started because its evaluator could be defeated. A replacement protocol (`HOLDOUT_PROTOCOL_v2.md`) is prepared: 720 completed trades for a 3 USD/oz effect (about 14 months), a Stage 1 check of real Demo spread and slippage, an evaluator with no override that anchors its lock in a Git tag, and three outcomes (Pass, Fail, Inconclusive). It states beforehand that the expected outcome is Inconclusive or Fail. It takes effect only with tag `v2.2.0`, and no holdout result will exist when applications close.

**What can and cannot be claimed.** It can be claimed that a net edge has not been demonstrated, that the earlier headline depended on a flawed filter, and that the method (net-of-cost engine, permutations, reference engine, pre-registered protocol) exposes such errors. It cannot be claimed that no edge exists, that the strategy is executable at the assumed costs (no real fills were measured), or that the result holds in another regime or at another broker.

**Limits.** One broker, one symbol, about 1.4 years, one falling market; LightGBM results depend on the platform; the live bot has been exercised only in a dry run; holdout rules are self-imposed.

**Use of AI tools.** Gemini helped to formulate the question. Claude wrote and tested the audit, the corrected engine, the reference engine, the evaluator, the protocol drafts and the documentation; the author set the goals and decisions, ran every Windows and MetaTrader 5 check and approved each change. Details are in the README.

*Figures come from `results/audit_h1_24_logreg.csv`, `results/chosen.json` and the README. Research code for learning, not investment advice.*
