# XAUUSD Quantitative Research: Testing Machine Learning Alpha Under Realistic Transaction Costs

This project tests whether a LightGBM model can beat real trading costs on gold (XAUUSD) data from 5-minute to 1-hour bars. Short answer: it doesn't.

## Summary

* The model can tell which hours the market will be active or quiet. AUC is **0.605**. Most of that comes from the time-of-day cycle. A plain lookup table of volatility by hour (`HourLookup`) scores 0.593, so the model adds only **0.012**.
* It can't call direction. AUC for up vs. down is **0.482**, which is a coin flip.
* The selected setup made **+0.227 USD/oz** per trade after costs on 26 test trades (t = 0.35, 95% CI −1.045 to +1.516). That is noise.
* Raise the minimum trade count to 50 and the picked setup loses **1.004 USD/oz** per trade over 118 test trades (t = −1.912).

## v1 vs v2

v1 had a gap filter that threw away US-session data. At H1/12 it left 0% of labelled rows in the US session. v2 has 30.8%. The EMA Cross H1/12 rule made +4.941 USD/oz per trade on the v1 test period (+0.580 on validation). In v2 it made +4.892 on validation and −0.668 on test. The profit moved from one period to the other, which is what noise looks like.

| | v1 | v2 |
| - | - | - |
| US-session share of labelled rows, H1/12 | 0% | 30.8% |
| `bar_count` check on resample | none | M15: 29 of 33,344 bars dropped (0.09%). H1: 41 of 8,342 dropped (0.49%) |
| Cost | fixed 0.30 USD/oz | per-bar spread (mean 0.29 on test trades) + 0.05 slippage |
| Candidates tested | 11 | 14 |
| Selected LightGBM | H1/12, 43 test trades, net −1.218 | M5/12, 26 test trades, net +0.227 |
| Volatility AUC | 0.506 | 0.605 |
| Direction AUC | 0.519 | 0.482 |
| Walk-forward windows with profit | 0 of 5 (total −202.21) | 1 of 5 (total −132.61) |
| EMA Cross H1/12, net per trade (test) | +4.941 | −0.668 |

Two caveats. The two LightGBM rows compare each version's chosen setup, which are different setups. And the jump in volatility AUC (0.506 to 0.605) most likely comes from getting the US hours back, since the hour-of-day pattern is strongest there. v1 has not been re-run on the same data to confirm that.

## Execution and costs

| Item | Assumption |
| - | - |
| Prices | Bid OHLC from MT5 |
| Spread | Per-bar, taken from M5 and smoothed when resampling. Median 0.24, p05 0.16, p95 0.28 USD/oz |
| Slippage | 0.05 USD/oz per trade |
| Commission and swap | 0 |
| Splits | Train, validation, test in time order. The setup is picked on validation only; test is reported once |
| Risk controls | ATR-based SL/TP, daily loss limit, kill-switch, duplicate-order guard on restart |

**Smoke test.** One real 0.01-lot order on an MT5 Demo account. It filled with retcode 10009 and 0.000 slippage. Spread at fill was 0.200. Daily stats showed −0.34 USD and no open positions were left behind. The kill-switch and the restart guard both worked.

That only shows the plumbing works. One Demo fill says nothing about edge, and Demo fills are easier than live ones.

## Results

| | | |
| --- | --- | --- |
| ![fig1](results/fig1_timeframes.png) | ![fig2](results/fig2_auc.png) | ![fig3](results/fig3_equity.png) |
| ![fig4](results/fig4_permutation.png) | ![fig5](results/fig5_cost_sensitivity.png) | ![fig6](results/fig6_walkforward.png) |
| ![fig7](results/fig7_importance.png) | ![fig8](results/fig8_ablation.png) | |

What happens when I ask for more trades (setup picked on validation, reported on test, USD/oz):

| Min trades | Candidates | Picked | Test trades | Gross | Net | t (test) |
| - | - | - | - | - | - | - |
| 20 | 14 | LightGBM M5/12 | 26 | 0.515 | 0.227 | 0.350 |
| 50 | 9 | LightGBM M5/24 | 118 | −0.712 | −1.004 | −1.912 |
| 100 | 5 | LightGBM M5/24 | 118 | −0.712 | −1.004 | −1.912 |

For the picked setup, permutation p = 0.205, and 1.000 after Bonferroni ×14. Walk-forward: 1 of 5 windows made money, total net −132.61 USD/oz.

How much is just the clock? Volatility AUC on the test set:

| Setup | All features | Hour-of-day only | No hour-of-day | `HourLookup` |
| - | - | - | - | - |
| M5/12 | 0.605 | 0.597 | 0.587 | 0.593 |
| M5/24 | 0.619 | 0.627 | 0.576 | 0.621 |
| M15/12 | 0.631 | 0.623 | 0.577 | 0.623 |
| H1/12 | 0.531 | 0.501 | 0.509 | 0.539 |

## Repo layout

```text
.
├── config.py                  # base paths, symbol & timeframe settings
├── params.py                  # central config, splits, thresholds, cost assumptions
├── connector.py               # MT5 terminal connection wrapper
├── data.py                    # historical bar export from MT5
├── clean.py                   # weekend gap filtering & bar_count validation
├── build_dataset.py           # clean M5 data, resample M15/H1, build features & labels
├── features.py                # technical, volatility & cyclical time-of-day features
├── labels.py                  # fixed-horizon ATR barrier labeling
├── test_leakage.py            # automated look-ahead & feature leakage checks
├── train.py                   # model training & validation selection
├── signals.py                 # probability-to-signal mapping
├── backtest.py                # dynamic-spread backtest & walk-forward engine
├── experiments.py             # v2 grid, min-trades sensitivity, permutation test, walk-forward
├── extra_analysis.py          # HourLookup baseline, 4-way ablation, block-bootstrap CIs
├── check_live_vs_backtest.py  # live vs. backtest parity verification
├── live.py                    # live bar & server-time alignment utilities
├── executor.py                # MT5 order execution, ATR SL/TP & risk guards
├── bot.py                     # live/dry-run trading loop with kill-switch
├── test_order.py              # 0.01-lot MT5 Demo execution smoke test
├── dashboard.py               # Streamlit results viewer
├── data/                      # raw M5 export (ignored in git)
├── results/                   # v2 tables, figures fig1..fig8, summary.md, chosen.json
├── results_v1/                # v1 tables and figures for comparison
├── requirements.txt
└── README.md
```

## How to run

The raw M5 export is not in the repo. `data.py` exports it from a MetaTrader 5 terminal (Windows). Without it, `experiments.py` cannot run.

```bash
python -m venv venv
venv\Scripts\activate            # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt

set PYTHONUTF8=1
python data.py                   # requires active MT5 terminal on Windows
python experiments.py
python extra_analysis.py --horizons 6,12,24

# Optional: view charts and metrics in browser
streamlit run dashboard.py
```

## Limitations

* **Overlapping labels.** Labels look 6 to 24 bars ahead, so neighbouring samples share information. The code purges as many bars as the horizon between train, validation and test, and between walk-forward folds. There is no sample-uniqueness weighting and no longer embargo, so some leakage inside the training set is still possible.
* **SL/TP for short trades is checked on Bid prices.** A short is closed at the Ask, so in reality a short TP triggers a spread later and a short SL a spread earlier. The backtest is slightly optimistic for shorts.
* **Slippage is charged once per trade (0.05 USD/oz), not once per side.** If slippage hits both entry and exit, real cost is higher.
* **Smoothed spread.** It comes from M5 data and misses the blow-outs around rollover and big news. Real costs are probably higher.
* **DST.** The US open moves by one hour in UTC between summer and winter, so `hour_sin/cos` may mix two regimes.
* **H1/24 LogReg needs a buy/sell split.** It is positive on validation (+0.965) and test (+1.616, 107 trades), but the H1 test has only about 940 bars with overlapping labels. It may be a long bias in a rising gold market.
* **Small data.** About 1.4 years, one symbol, one broker, 26 trades for the selected setup. Block-bootstrap doesn't capture the trend difference between train and test, so the intervals are probably too tight.
* **Thin execution evidence.** One Demo order. No multi-day run, no live slippage data.

## Next steps (v3)

1. **Meta-labeling with triple-barrier labels, and purged CV.** Use a simple main signal. LightGBM only decides trade or skip, and size. Compare against an `HourLookup` filter in the same role. Pass: the lower end of the net-per-trade CI is above 0 over at least 200 trades.
2. **Use the volatility forecast to size trades, not to guess direction.** That is the one place the model has signal. Only enter when expected range is at least k times spread plus slippage. Skip rollover and news windows. Log real spread and slippage on every fill.
3. **5 to 8 years of H1–H4 data, plus DXY and 10Y real yield.** Tag rate regimes, use expanding walk-forward, and join macro data as-of its release time so nothing leaks.

Before any live money: at least 200 forward paper trades with measured costs, a net CI whose lower end is above 0, and no setup that changes sign between validation and test.

## References

- Bailey, D. H., & López de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality. *Journal of Portfolio Management*, 40(5), 94–107.
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. John Wiley & Sons.

## Disclaimer

Research code for learning. Not investment advice. Leveraged trading can lose more than your deposit.
