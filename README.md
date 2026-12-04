# XAUUSD Quantitative Research: Testing Machine Learning Signals Under Realistic Transaction Costs

In late 2023, I traded gold and other instruments on MetaTrader 5 using my personal savings. Over a two-month period, I placed 851 trades, more than half of which had no stop-loss order, and eventually lost the entire account. Although my win rate was 57%, my average loss per losing trade (USD 6.40) was more than twice my average win per winning trade (USD 2.97). This experience showed me that a seemingly respectable win rate alone says little about whether a trading strategy is profitable. At the time, I could not determine whether I had any underlying trading edge or how much transaction costs and position sizing had contributed to the outcome. This repository is my attempt to investigate that question more rigorously: can a machine learning signal for gold maintain positive expectancy after realistic transaction costs, and is the available evidence strong enough to support that conclusion?

The data are one MetaTrader 5 export of 100,000 M5 bars (2025-07-08 to 2026-12-03, one broker, one symbol), aggregated to 15-minute and 1-hour bars. Release v2.1 is a re-analysis of the same data and the same test period examined in v1 and v2, following the plan in `PLAN_v2.1.md`; it can correct and qualify earlier claims but cannot provide new out-of-sample evidence.

## Summary

* **No setup shows a net trading expectancy that is statistically distinguishable from zero.** Among 14 candidate configurations, the one selected on validation is LogReg on H1 bars with a 24-bar horizon. On 107 test trades its net trading expectancy is +1.852 USD/oz with a 95% block-bootstrap interval of −3.001 to +6.550, a permutation p-value of 0.200 and a Bonferroni-adjusted p-value of 1.0.
* **That result cannot be distinguished from what its directional exposure alone produces.** Gold fell 15.6% over the test window. The strategy was short in 84 of its 107 trades (+2.908 USD/oz per trade) and long in 23 (−2.005). Holding the same entries and randomising only the direction, while keeping 23 long and 84 short, produces an average of 1.531 USD/oz, and the observed 1.852 sits at the 56th percentile of that distribution (p = 0.441). A rule that was always short earned +2.540 per trade on 192 trades.
* **The selected model's forecasts show no demonstrated skill.** For H1/24 LogReg on the test set, volatility AUC is 0.475 (95% interval 0.400 to 0.573) against 0.526 for `HourLookup`, and direction AUC is 0.514 (0.412 to 0.637). Both intervals include 0.5, and the volatility AUC is below the hour-of-day lookup. (`results/summary.md`)
* **For M15/12 LightGBM, most of the separation of active from quiet hours comes from the time-of-day cycle.** Its volatility AUC is 0.630 against 0.623 for a lookup table of volatility by hour (`HourLookup`). Direction AUC is 0.480, with a 95% interval of 0.431 to 0.539, so there is no evidence of directional skill in this setup.
* **The selection is fragile.** Selecting with a single LightGBM seed instead of the 20-seed average picked six different configurations across the 20 seeds, and the choice between LogReg H1/24 and LightGBM M15/12 changed when the execution model changed from Bid-only to Bid/Ask.

## What changed in v2.1

| Area | v2 | v2.1 |
| - | - | - |
| LightGBM | single seed 42 | deterministic training, mean probability of 20 seeds fixed in `params.py` |
| Execution | Bid prices for all triggers, spread subtracted afterwards | buy at Ask, sell at Bid, short stops and targets checked on Bid plus spread |
| Slippage | 0.05 USD/oz per trade | 0.05 USD/oz per trade, with 0.10 reported as a sensitivity |
| Live bot | trained separately from the research pipeline, no `rmin` filter, fixed M5 bars | builds bars from M5 exactly as research does, applies the `rmin` filter, uses the exported model's timeframe and horizon |
| Selected on validation (as committed) | LightGBM M5/12, seed 42 (26 test trades, net +0.227; `results/chosen.json` at tag `v2`) | LogReg H1/24 (107 test trades, net +1.852) |
| Gap-filter claim | "the v1 filter dropped US-session data, which explains the AUC jump" | the first half holds at H1/12; the second half is not supported by a controlled comparison |

`results/engine_comparison.csv` scores the same fitted models under both execution rules. Holding the signals fixed, the Bid/Ask correction raised net expectancy in 11 of 18 ML configurations, lowered it in 5, and 2 had no test trades, with changes between −0.27 and +0.25 USD/oz. The correction therefore does not move results in one direction. It changed the selected configuration because the validation t-statistic of M15/12 LightGBM fell from 0.45 to 0.24, which brought it below LogReg H1/24 at 0.39. The 0.45 comes from re-scoring the 20-seed ensemble under the old Bid-only rule: in that setting M15/12 LightGBM had the highest validation t-statistic (9 test trades, net −0.642 under the old rule and −0.395 under Bid/Ask). This reconstruction is not the v2 result as committed, which was the single-seed M5/12 LightGBM model above. (`results/engine_comparison.csv`)

## Trading unit economics (H1/24 LogReg, test set, USD/oz per trade)

| Item | Value |
| - | - |
| Gross trading expectancy | 2.140 (95% CI −2.712 to 6.834) |
| Mean transaction-cost drag | 0.288 (about 0.238 spread, 0.050 slippage) |
| Net trading expectancy | 1.852 (95% CI −3.001 to 6.550) |
| Net with 0.10 slippage | 1.802 (95% CI −3.051 to 6.500) |
| Drag as a share of gross | 13.4% |
| Break-even drag | 2.140, about 7.4 times the mean drag |

For this configuration the transaction-cost drag is small relative to the gross figure, which is why net expectancy is positive; the uncertainty comes from the gross trading expectancy itself, whose interval includes zero. Across the grid the picture is the opposite: of the 16 ML configurations that produced test trades, 12 had a gross trading expectancy below the 0.288 average drag, and only 4 had a positive net trading expectancy (M15/6 LightGBM on 7 trades, H1/6 LogReg on 28, H1/12 LogReg on 75 and H1/24 LogReg on 107). On M5/12, the setup that produces the most trades, LightGBM has a gross trading expectancy of −0.112 on 262 trades, so the drag turns a slightly negative gross figure into −0.399 net.

The H1/24 LogReg profit is concentrated in particular sessions: Asia 39 trades at +8.99 net, London 22 at +6.61, New York 44 at −6.47, Late (21–24 UTC) 2 at −6.73 (too few trades to interpret). Walk-forward results are positive in 4 of 5 windows (total +301.2 USD/oz), but window 4 contributes +85.1 from 9 trades and window 1 contributes +132.1.

## Directional decomposition (H1/24 LogReg, test)

| | Trades | Win rate | Net per trade | Profit factor | Mean holding bars |
| - | - | - | - | - | - |
| Strategy, all | 107 | 54.2% | +1.852 | 1.17 | 5.3 |
| Strategy, long | 23 (21.5%) | 43.5% | −2.005 | 0.88 | 4.1 |
| Strategy, short | 84 (78.5%) | 57.1% | +2.908 | 1.30 | 5.6 |
| Always long | 189 | 42.3% | −2.994 | 0.78 | 5.2 |
| Always short | 192 | 56.8% | +2.540 | 1.24 | 5.1 |
| Buy and hold, whole test window | 1 | | −681.2 (−15.6%) | | |

Two permutation tests appear in this repository. The one in `experiments.py` (figure 4, p = 0.200) gives each signal time an independent random direction and re-simulates the trades, so the numbers of long and short trades and the sequence of trades change from draw to draw. The one in `directional_decomposition.py` (p = 0.441) shuffles directions over the strategy's fixed entries and keeps 23 long and 84 short trades, which separates timing from directional bias; it is the test that decision rule 4 refers to.

The largest drawdown of the strategy is −235.4 USD/oz, and short trades account for −211.1 of it. The always-short rule has a drawdown of −198.5 on the same window. Decision rule 4 in the plan required the net result to exceed the 95th percentile of the permutations (4.851); it reaches the 56th percentile. The buy-and-hold figure holds through weekends, while strategy trades whose window crosses a gap are skipped, so the comparison is indicative.

## Controlled gap-filter comparison

The v1 rule treated any missing bar as a gap, whereas v2 treats only breaks of three hours or longer as gaps. `controlled_v1_v2.py` keeps the bars, features, horizon, seeds and the validation and test start times identical and changes only that threshold.

| | H1/12 | M5/12 |
| - | - | - |
| Labelled rows, v1 / v2 | 3,874 / 7,216 | 95,500 / 98,903 |
| New York share of labelled rows, v1 / v2 | 0.0% / 30.8% | 32.9% / 34.2% |
| Volatility AUC on common test rows, LogReg, v1 / v2 | 0.558 / 0.530 | 0.578 / 0.578 |
| Volatility AUC on common test rows, LightGBM, v1 / v2 | 0.529 / 0.501 | 0.609 / 0.608 |

At H1/12 the v1 rule removes every New York row, which is consistent with 12-hour label windows starting between 10:00 and 21:00 UTC always crossing the daily break. At M5/12 the effect is negligible. The earlier README attributed the rise in volatility AUC from v1 to v2 to the recovered US hours, but on the rows both variants share (which at H1 contain no New York bars) the AUC is not higher under v2, and the confidence intervals overlap. That explanation is therefore not supported, and the AUC difference between releases more likely reflects different selected setups and a different cost model.

## Execution and costs

| Item | Assumption |
| - | - |
| Prices | Bid OHLC and a per-bar spread from MT5; a buy enters at the next open plus spread and exits on Bid, a sell enters on Bid and is stopped or targeted on Bid plus spread |
| Spread | One value per bar; resampled bars use the mean M5 spread. Median 0.24, 5th percentile 0.16, 95th percentile 0.28 USD/oz |
| Slippage | 0.05 USD/oz once per completed trade (0.10 as a sensitivity) |
| Stop and target | ATR-based, scaled by the square root of the horizon divided by 12; if both fall in one bar the stop is assumed first |
| Commission and swap | 0 |
| Splits | Train, validation and test in time order with a purge of one horizon; the setup is chosen on validation only |

**Execution evidence.** The v2 README reported a single 0.01-lot order on an MT5 Demo account, but its trade log was not kept, so no values from it are reproduced here. The only verified live-side evidence in this release is a dry-run on 2026-12-04 on an MT5 Demo account (`XAUUSDm`, H1), in which the bot connected, computed probabilities and then skipped a SELL signal because it was 484 seconds past the bar close (limit 120 seconds). No order was sent and no fill, slippage or latency was measured.

## Tests

The `pytest` suite (27 tests on Linux and Windows) checks the engine, the research-to-live signal pipeline, reproducibility, look-ahead leakage, the directional decomposition and the controlled experiment. These are unit tests on synthetic bars, with a stand-in model for the live pipeline. Two further tests use the MT5 export when it is present. No automated test connects to MetaTrader 5, so the dry-run above is the only contact with a real terminal, and `bot.py` order sending has not been exercised in this release.

## Reproducibility

Reported results were generated on Linux (Python 3.13, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, lightgbm 4.7.0); `results/manifest.json` records the data hash and versions. On Windows (Python 3.12.0, same package versions) the full pytest suite passes and LogReg results reproduce, including the H1/24 export check. LightGBM does not: the M15/12 refit gives 10 test trades and +0.179 net per trade instead of 9 and −0.395, and in the controlled comparison the M5/12 LightGBM validation selection picked `rmin` = 8.0 instead of 0.0. LightGBM conclusions in this repository should therefore be read as platform-specific, and the cause is traced to last-bit differences in floating-point features (`vol_20`, `vol_ratio`, `hour_sin`, `hour_cos`, `ret_*`): fitting on Linux with the feature file exported from Windows reproduces the Windows result exactly (see `RESEARCH_LOG.md`). The configuration selected on validation, LogReg H1/24, is the same on both platforms.

## Results

| | | |
| --- | --- | --- |
| ![fig1](results/fig1_timeframes.png) | ![fig2](results/fig2_auc.png) | ![fig3](results/fig3_equity.png) |
| ![fig4](results/fig4_permutation.png) | ![fig5](results/fig5_cost_sensitivity.png) | ![fig6](results/fig6_walkforward.png) |
| ![fig8](results/fig8_ablation.png) | | |

Sensitivity to the minimum number of validation trades (setup chosen on validation, reported on test, USD/oz):

| Min trades | Candidates | Chosen | Test trades | Gross | Net | t (test) |
| - | - | - | - | - | - | - |
| 20 | 14 | LogReg H1/24 | 107 | 2.140 | 1.852 | 0.776 |
| 50 | 9 | LogReg H1/24 | 107 | 2.140 | 1.852 | 0.776 |
| 100 | 5 | LogReg M15/12 | 137 | −0.353 | −0.636 | −0.894 |

Seed sensitivity of LightGBM (20 seeds, test net per trade): M5/12 ranges from −1.265 to +0.904 with 20% of seeds positive, and the ensemble gives −0.399 on 262 trades. M15/12 ranges from −2.843 to +1.463 with 20% positive, and the ensemble gives −0.395 on 9 trades. Re-running the validation selection with each seed alone chose H1/12 LightGBM six times, M5/12 six times, LogReg H1/24 four times, M5/24 twice, and H1/24 and M15/12 once each. Because H1/24 LogReg has no seed dependence, the 20-seed ensemble does not change that choice.

How much is the clock? Volatility AUC on the test set:

| Setup | All features | Hour-of-day only | No hour-of-day | `HourLookup` |
| - | - | - | - | - |
| M5/12 | 0.606 | 0.597 | 0.588 | 0.593 |
| M5/24 | 0.620 | 0.628 | 0.577 | 0.621 |
| M15/12 | 0.630 | 0.624 | 0.575 | 0.623 |
| H1/12 | 0.533 | 0.511 | 0.520 | 0.539 |

## Repo layout

```text
.
├── config.py, params.py        # paths, symbol, timeframe; all numeric assumptions and seeds
├── connector.py, data.py       # MT5 connection and M5 export
├── clean.py                    # cleaning, gap flags, shared resampling to M15/H1
├── features.py, labels.py      # features and ATR-barrier labels
├── ensemble.py, train.py       # deterministic LightGBM, 20-seed ensemble
├── backtest.py                 # Bid/Ask trade simulation and metrics
├── signals.py                  # signal rules and the live bar pipeline
├── experiments.py              # grid, selection, permutation test, walk-forward, summary
├── seed_sweep.py               # per-seed LightGBM results
├── extra_analysis.py           # HourLookup baseline and feature ablation
├── engine_comparison.py        # old and new execution rules on identical models
├── directional_decomposition.py
├── controlled_v1_v2.py
├── export_model.py             # model bundle for live checks
├── evaluate_holdout.py         # lock, export, count and evaluate the pre-specified holdout
├── posthoc_risk_power.py       # post-hoc risk comparison and rough power calculation
├── holdout/                    # frozen model, lock record, rehearsal and export log
├── live.py, bot.py, executor.py, risk.py, live_price.py, check_live_vs_backtest.py, dashboard.py
├── manifest.py, verify_golden.py
├── platform_check.py           # locates where LightGBM results diverge between two machines
├── test_*.py                   # pytest suite
├── results/                    # v2.1 tables and figures, manifest.json
├── results_v1/                 # v1 outputs; summary_v1.md is kept in its original Vietnamese
├── PLAN_v2.1.md, RESEARCH_LOG.md
├── HOLDOUT_PROTOCOL.md, POSTHOC_RISK_POWER.md
└── requirements.txt
```

## How to run

The raw M5 export is not in the repository; `data.py` exports it from a MetaTrader 5 terminal on Windows.

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
set PYTHONUTF8=1
python data.py                   # refuses to overwrite the export once the holdout is locked
pytest -q
python experiments.py
python extra_analysis.py --horizons 6,12,24
python seed_sweep.py
python engine_comparison.py
python directional_decomposition.py
python controlled_v1_v2.py
python export_model.py --tf H1 --horizon 24 --model LogReg
python bot.py --max-bars 3       # dry run; add --send only on a Demo account
```

## Limitations

### Evidence status

* **The test window is contaminated.** It was examined in v1 and v2, and in exploratory runs made before `PLAN_v2.1.md` (LightGBM seeds 1–10 and 42, a trial Bid/Ask engine, a Long/Short split of H1/24 LogReg, and a v1/v2 gap-filter comparison). The directional decomposition was planned after its basic split had already been seen. The plan and the first 20-seed ensemble results were committed together in `dd49106`, so git history cannot show that the plan came first. v2.1 is a disciplined re-analysis and provides no new out-of-sample evidence.
* **Selection is weak and multiple testing is only partly addressed.** The selected configuration had a validation t-statistic of 0.39. The choice changes with the execution model and with the minimum-trade threshold. The Bonferroni adjustment covers only the 14 candidates and does not account for earlier looks at the test window.

### Sample and market regime

* **Trade counts are thin.** Of the four ML configurations with positive net trading expectancy on test, M15/6 LightGBM rests on 7 trades, H1/6 LogReg on 28, H1/12 LogReg on 75 and H1/24 LogReg on 107. M15/12 LightGBM, whose net expectancy is negative, rests on 9. More trades would not by themselves remove the contamination or the dependence on one market regime.
* **The H1/24 LogReg result depends on direction in a falling market.** Gold fell 15.6% over the test window. Short trades returned +2.908 USD/oz each (84 trades) and long trades −2.005 (23 trades). Holding entries and the 23/84 split fixed, the observed 1.852 sits at the 56th percentile of the direction permutations (p = 0.441). An always-short rule earned +2.540 per trade on 192 trades. Timing skill cannot be distinguished from directional exposure.
* **Risk compares poorly with the always-short rule (post-hoc, descriptive).** The strategy's total net result (+198.2 USD/oz) is smaller than its maximum drawdown on closed trades (235.4). Always short earned +487.7 with a drawdown of 198.5. Always short is a hindsight benchmark in a falling window, not a recommended rule. A rough power calculation indicates that 200 trades would detect only an effect of about 5 USD/oz per trade with 80% power. (`POSTHOC_RISK_POWER.md`)
* **Behaviour in other regimes is unknown.** No sideways or rising test regime was evaluated. A persistent short tilt would be expected to work against the strategy in a rising market. In a sideways market, any profit would have to come from something other than sustained drift, and this study did not detect timing skill. These are risks inferred from the decomposition, not measured outcomes.
* **Direction forecasting is not supported in the two setups reported here.** For M15/12 LightGBM, direction AUC is 0.480 (95% interval 0.431 to 0.539). For the selected H1/24 LogReg it is 0.514 (0.412 to 0.637). Both intervals include 0.5.

### Data and execution

* **One data source.** All results come from a single MetaTrader 5 export of `XAUUSDm`: one broker, 100,000 M5 bars from 2025-07-08 to 2026-12-03, about 1.4 years. Prices, spreads and session breaks have not been compared with any other source.
* **No execution evidence.** The only verified live-side evidence is one dry-run on 2026-12-04 on an MT5 Demo account, in which a SELL signal was skipped because it was 484 seconds past the bar close (limit 120 seconds). No order was sent. Fill price, slippage and latency have not been measured, and order sending in `bot.py` has not been exercised in this release.
* **Costs are assumptions.** There is one spread value per bar (resampled bars use the mean M5 spread), so widening around rollover and news is not captured. Slippage of 0.05 USD/oz is charged once per trade, not once per side. Commission and swap are set to 0. The bot's risk filters (maximum spread, blackout windows) are not simulated.
* **Intrabar order is unknown.** When stop and target fall in the same bar, the stop is assumed first.
* **Gap handling is inconsistent.** The backtest skips trades whose holding window contains a flagged gap, using information from after entry. No equivalent rule was identified in the live signal path, and the effect has not been measured.

### Modelling and measurement

* **Overlapping labels.** Labels look 6 to 24 bars ahead. Splits and walk-forward folds are purged by one horizon, but there is no sample-uniqueness weighting or longer embargo, so some dependence inside the training set remains.
* **Intervals are probably too narrow.** Block-bootstrap intervals do not capture the difference in trend between train and test.
* **LightGBM is platform-dependent.** Last-bit differences in floating-point features change its results (see Reproducibility).
* **Sessions** use fixed UTC hours and ignore daylight saving.

## What this study can and cannot claim

| A disciplined re-analysis of this dataset can claim | It cannot claim |
| - | - |
| The selected configuration has not demonstrated a net edge: its 95% interval (−3.001 to +6.550) includes zero, the permutation p-value is 0.200 and the Bonferroni-adjusted p-value is 1.0. | That no edge exists. |
| The H1/24 LogReg figure of +1.852 is not distinguishable from what its long/short mix produces on the same entries (p = 0.441). Decision rule 4 is not met. | Timing skill, directional skill, or usefulness of the short bias in another regime. |
| Selection is sensitive to the execution model, the minimum-trade rule and, for LightGBM, the seed. | That the selected configuration is stably the best. |
| The v1 gap filter removed the New York session from the H1/12 labelled rows. The earlier AUC explanation is not supported. | How the gap filter affects prediction inside the New York session at H1. |
| For M15/12 LightGBM, most volatility discrimination is matched by time of day (AUC 0.630 against 0.623 for `HourLookup`). | That this finding generalises to other configurations or to other data. |
| For the selected H1/24 LogReg, neither forecast shows demonstrated skill: volatility AUC 0.475 (0.400 to 0.573) against 0.526 for `HourLookup`; direction AUC 0.514 (0.412 to 0.637). | Forecasting skill, in volatility or in direction, at H1/24. |
| Under the stated cost assumptions, the mean drag on H1/24 LogReg is small relative to its (uncertain) gross expectancy. | That the strategy is executable at those costs. |
| The code and analysis expose specific errors in earlier releases. | New out-of-sample evidence, a durable edge, or readiness for live trading. |

## Future work / stricter protocol

None of the steps below had been carried out when this list was written. `HOLDOUT_PROTOCOL.md`, locked with tag `v2.1.2`, specified steps 1 and 3 and parts of 2, 4 and 6; it has since been withdrawn (see "Pre-specified holdout" below). No holdout result exists.

1. **Lock an untouched holdout before any design or trial.** Use only data after 2026-12-03. Before any computation on it, commit and tag, separately from results, the code, features, labels, model, seeds, thresholds, cost assumptions, decision rules and end condition. Record a data hash on export and evaluate once. Any change after seeing the result requires a new holdout.
2. **Control multiple testing across the entire research history.** Maintain a trial register covering v1, v2, exploratory runs and all later variants. Name one primary configuration and one primary hypothesis in advance and label everything else exploratory. Fix the correction method (for example Bonferroni over the registered family, or the Deflated Sharpe Ratio) and the claim thresholds before evaluation.
3. **Fix the minimum sample size before looking.** Derive the required number of trades from a written power analysis that states the smallest effect of interest and accounts for dependence. Treat 200 trades as a floor, not as proof of adequate power. If the pre-specified number is not reached, report the result as inconclusive. Do not inspect interim performance unless a stopping rule was declared in advance.
4. **Test across regimes.** Define rising, falling and sideways regimes in advance using only information available at the time, with a minimum trade count per regime. For each regime report the long/short split, always-long, always-short and the count-preserving direction permutation. A regime that does not occur in the holdout remains untested.
5. **Test across data sources.** Apply the frozen model to a second broker's gold data and compare bars, spreads, signals and results. Same-date data from another broker tests source dependence only; it is not an independent sample of market conditions.
6. **Collect forward execution data on an MT5 Demo account.** Log bar-close time, decision time, skip reasons, requested price, Bid and Ask at the decision, fill price, latency and realised spread, including rejected orders. Compare these with the per-bar spread and the 0.05 USD/oz slippage assumption. Demo fills may not represent real-account fills.
7. **Remove known implementation dependencies before freezing.** Make gap handling identical in the backtest and the live path, using only information available at entry. Specify platform and feature precision for LightGBM in advance and verify cross-platform agreement.
8. **Test a volatility or regime filter as a separate, pre-declared hypothesis.** Compare it with an `HourLookup` filter in the same role on the untouched holdout, requiring a net interval above zero and meeting the sample requirement in step 3.

## Pre-specified holdout (withdrawn)

**The holdout locked with `v2.1.2` was withdrawn before its start time (2026-12-07 00:00 UTC) and never took effect.** The evaluator accepted a changed lock file, a flag let it report after frozen items had changed, the net-edge permutation test used gross results, and the gap rule used information from after entry (`RESEARCH_LOG.md`, entry 11). No holdout result was computed. The text and commands below describe the withdrawn design and are kept for the record; do not run them. A corrected engine and a replacement protocol are being prepared on branch `v2.2.0-dev`.

The withdrawn design evaluated the frozen H1/24 LogReg configuration on data from the first Monday after the lock (`holdout/lock.json`). The smallest effect of interest is 3 USD/oz net per trade, which requires 554 completed trades (about 13 months at the earlier trade rate), with a calendar limit of 24 months. The decision rules are in `HOLDOUT_PROTOCOL.md`. Until the end condition is met, only the number of completed trades is checked.

```bash
python evaluate_holdout.py export     # new dated export; do not run data.py during the holdout
python evaluate_holdout.py count      # completed trades only
python evaluate_holdout.py evaluate   # refuses until the end condition is met
```

## Use of AI tools

The research question was formed by the repository author together with Gemini (Google), starting from the author's own question whether machine learning can help a trader decide better. The author set the goals and decision criteria in `PLAN_v2.1.md` (net expectancy after Bid/Ask spread and slippage, block-bootstrap intervals, permutation tests, seed sensitivity and a minimum number of trades) and approved the plan; AI tools, including Claude, helped to draft and structure the document and to critique it. The author ran all Windows and MetaTrader 5 checks and noticed that LightGBM results on Windows differed from those on Linux. Claude (Anthropic) wrote `platform_check.py` and the diagnosis that traced the difference to last-bit floating-point differences in the features, including the refit on Linux with features exported from Windows. Claude also implemented much of the v2.1 code, including the Bid/Ask engine, the engine-comparison, decomposition and gap-filter experiments and their tests, and assisted with refactoring, Linux sandbox verification and documentation drafts, recorded via `Co-Authored-By` trailers on commits from `dd49106` onward. The author reviewed and edited the documentation, cross-checked it against Gemini and GPT, and takes responsibility for the reported conclusions. Steps 0 and 1 were committed together in `dd49106`, whose message says "pre-register", so git history cannot show that the plan preceded the first seed results; this repository therefore calls it an analysis plan, not a pre-registration.

For `v2.1.2`, Claude wrote the post-hoc risk and power analysis, drafted `HOLDOUT_PROTOCOL.md` and the accompanying documentation, and wrote `evaluate_holdout.py`, its tests and the overwrite guard in `data.py`. Claude also proposed the options for the effect size, the calendar limit and gap handling, and the regime cut-offs. The author chose an effect size of 3 USD/oz and wrote the reason for it, set the 24-month limit, kept the existing gap rule and approved the regime definition.

## References

- Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management*, 40(5), 94–107.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. John Wiley & Sons.

## Disclaimer

Research code for learning purposes, not investment advice. Leveraged trading can lose more than the deposit.
