# Experiment summary (generated)

- Candidates eligible for selection: **14** (timeframe x horizon x model)
- Selected on validation: **LogReg, H1, horizon 24 bars**, threshold 0.4, volatility filter 0.0
- Validation t-statistic: 0.39
- Test: **107 trades**; gross trading expectancy 2.140 (95% CI -2.712 to 6.834) USD/oz
- Net trading expectancy (mean transaction-cost drag 0.29): 1.852 (95% CI -3.001 to 6.550)
- Break-even cost: 2.140 USD/oz
- Slippage sensitivity (0.10 USD/oz, same trades): net trading expectancy 1.802 (95% CI -3.051 to 6.500); walk-forward total 289.45
- Direction permutation test: p = 0.1998; Bonferroni x14: p = 1.0000
- Walk-forward: 4/5 windows with positive net PnL; total 301.20 USD/oz
- Volatility AUC (flat vs. active): 0.475 (95% CI 0.400 to 0.573)
- Direction AUC: 0.514 (95% CI 0.412 to 0.637)
- Against HourLookup (test): log loss 1.0843 vs 1.1203; volatility AUC 0.475 vs 0.526; direction AUC 0.514 vs 0.508
- Sensitivity to the minimum validation trade count: >= 20 trades: LogReg H1/24 (test 107 trades, net per trade 1.85); >= 50 trades: LogReg H1/24 (test 107 trades, net per trade 1.85); >= 100 trades: LogReg M15/12 (test 137 trades, net per trade -0.64)

## Conclusion
**No statistical evidence of a net edge** (the confidence interval includes zero or the adjusted p-value is not below 0.05).

Execution: Bid/Ask on bar data with one spread value per bar (resampled bars use the mean M5 spread); the order of SL and TP inside a bar is unknown, so SL is assumed first.

Limitations: the block bootstrap does not capture trend differences between train and test, so intervals may be optimistic; one symbol, one broker, one period; Bonferroni is conservative because candidates are correlated.