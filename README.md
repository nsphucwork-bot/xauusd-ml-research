# XAUUSD Quantitative Research: Testing Machine Learning Signals Under Realistic Transaction Costs

In late 2023, I traded gold and other instruments on MetaTrader 5 using my personal savings. Over a two-month period, I placed 851 trades, more than half of which had no stop-loss order, and eventually lost the entire account. Although my win rate was 57%, my average loss per losing trade (USD 6.40) was more than twice my average win per winning trade (USD 2.97). This experience showed me that a seemingly respectable win rate alone says little about whether a trading strategy is profitable. At the time, I could not determine whether I had any underlying trading edge or how much transaction costs and position sizing had contributed to the outcome. This repository is my attempt to investigate that question more rigorously: can a machine learning signal for gold maintain positive expectancy after realistic transaction costs, and is the available evidence strong enough to support that conclusion?

The data are one MetaTrader 5 export of 100,000 M5 bars (2025-07-08 to 2026-12-03, one broker, one symbol), aggregated to 15-minute and 1-hour bars. Release v2.1 is a re-analysis of the same data and the same test period examined in v1 and v2, following the plan in `PLAN_v2.1.md`; it can correct and qualify earlier claims but cannot provide new out-of-sample evidence.

## Summary

* **No setup shows a net trading expectancy that is statistically distinguishable from zero.** Among 14 candidate configurations, the one selected on validation is LogReg on H1 bars with a 24-bar horizon. On 107 test trades its net trading expectancy is +1.852 USD/oz with a 95% block-bootstrap interval of −3.001 to +6.550, a permutation p-value of 0.200 and a Bonferroni-adjusted p-value of 1.0.
* **That result is better explained by direction of drift than by timing.** Gold fell 15.6% over the test window. The strategy was short in 84 of its 107 trades (+2.908 USD/oz per trade) and long in 23 (−2.005). Holding the same entries and randomising only the direction, while keeping 23 long and 84 short, produces an average of 1.531 USD/oz, and the observed 1.852 sits at the 56th percentile of that distribution (p = 0.441). A rule that was always short earned +2.540 per trade on 192 trades.
* **The model separates active from quiet hours mostly through the time-of-day cycle.** For the M15/12 LightGBM setup, volatility AUC is 0.630 against 0.623 for a lookup table of volatility by hour (`HourLookup`). Direction AUC is 0.480, with a 95% interval of 0.431 to 0.539, so there is no evidence that direction is predictable.
* **The selection is fragile.** Selecting with a single LightGBM seed instead of the 20-seed average picked six different configurations across the 20 seeds, and the choice between LogReg H1/24 and LightGBM M15/12 changed when the execution model changed from Bid-only to Bid/Ask.

## What changed in v2.1

| Area | v2 | v2.1 |
| - | - | - |
| LightGBM | single seed 42 | deterministic training, mean probability of 20 seeds fixed in `params.py` |
| Execution | Bid prices for all triggers, spread subtracted afterwards | buy at Ask, sell at Bid, short stops and targets checked on Bid plus spread |
| Slippage | 0.05 USD/oz per trade | 0.05 USD/oz per trade, with 0.10 reported as a sensitivity |
| Live bot | trained separately from the research pipeline, no `rmin` filter, fixed M5 bars | builds bars from M5 exactly as research does, applies the `rmin` filter, uses the exported model's timeframe and horizon |
| Selected on validation | LightGBM M15/12 (9 test trades, net −0.642) | LogReg H1/24 (107 test trades, net +1.852) |
| Gap-filter claim | "the v1 filter dropped US-session data, which explains the AUC jump" | the first half holds at H1/12; the second half is not supported by a controlled comparison |

`results/engine_comparison.csv` scores the same fitted models under both execution rules. Holding the signals fixed, the Bid/Ask correction raised net expectancy in 11 of 18 ML configurations, lowered it in 5, and 2 had no test trades, with changes between −0.27 and +0.25 USD/oz. The correction therefore does not move results in one direction. It changed the selected configuration because the validation t-statistic of M15/12 LightGBM fell from 0.45 to 0.24, which brought it below LogReg H1/24 at 0.39.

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

The H1/24 LogReg profit is concentrated in particular sessions: Asia 39 trades at +8.99 net, London 22 at +6.61, New York 44 at −6.47. Walk-forward results are positive in 4 of 5 windows (total +301.2 USD/oz), but window 4 contributes +85.1 from 9 trades and window 1 contributes +132.1.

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
├── live.py, bot.py, executor.py, risk.py, live_price.py, check_live_vs_backtest.py, dashboard.py
├── manifest.py, verify_golden.py
├── test_*.py                   # pytest suite
├── results/                    # v2.1 tables and figures, manifest.json
├── results_v1/                 # v1 outputs; summary_v1.md is kept in its original Vietnamese
├── PLAN_v2.1.md, RESEARCH_LOG.md
└── requirements.txt
```

## How to run

The raw M5 export is not in the repository; `data.py` exports it from a MetaTrader 5 terminal on Windows.

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
set PYTHONUTF8=1
python data.py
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

* **Overlapping labels.** Labels look 6 to 24 bars ahead, so neighbouring rows share information. Splits and walk-forward folds are purged by one horizon, but there is no sample-uniqueness weighting or longer embargo, so some dependence inside the training set remains.
* **One spread per bar.** Bid/Ask is built from a single spread value per bar, and resampled bars use the mean M5 spread. Widening around rollover and news is not captured, and the order of stop and target inside a bar is unknown (the stop is assumed first).
* **Slippage** is charged once per trade, not once per side.
* **Selection and sample size.** About 1.4 years, one symbol and one broker. The test period was seen in v1, v2 and during the exploratory work listed in `PLAN_v2.1.md`, and a falling market dominates it. Block-bootstrap intervals do not capture the difference in trend between train and test and are probably too narrow.
* **Number of trades.** The M15/12 LightGBM and M15/6 LightGBM test results rest on 9 and 7 trades.
* **Time zones and sessions.** Sessions use fixed UTC hours and ignore daylight saving.
* **Platform dependence of LightGBM** is described under Reproducibility.
* **Live side.** The bot's risk filters (maximum spread, blackout windows) are not simulated in the backtest, and no forward execution data exist.

## Next steps

1. **Test whether a volatility or regime filter has a role in a separate strategy.** The model's only consistent signal is the active-versus-quiet forecast, and most of it comes from the hour of day. A direct test is to apply a volatility filter to a simple rule with a pre-declared hypothesis and compare against an `HourLookup` filter in the same role, requiring a net interval above zero over at least 200 trades.
2. **Extend forward execution logging on an MT5 Demo account.** For every order, record the requested price, Bid and Ask at the decision, the fill price, the latency and the realised spread, so the per-bar spread and 0.05 USD/oz slippage assumptions can be compared with measured values.

## Use of AI tools

The research question, pre-registered plan, evaluation criteria, and all Windows and MetaTrader 5 checks, including spotting and diagnosing the cross-platform LightGBM discrepancy, were carried out by the repository author, who takes responsibility for all reported conclusions. Claude (Anthropic) assisted with code refactoring, unit tests, Linux sandbox verification, and documentation drafts, recorded via `Co-Authored-By` trailers on commits `dd49106` through `a862d03` (Steps 0 and 1 were committed together in `dd49106`, so git history alone does not prove the plan preceded the first seed results). Additional AI tools were used for independent methodological critique and consistency reviews.

## References

- Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio. *Journal of Portfolio Management*, 40(5), 94–107.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. John Wiley & Sons.

## Disclaimer

Research code for learning purposes, not investment advice. Leveraged trading can lose more than the deposit.
