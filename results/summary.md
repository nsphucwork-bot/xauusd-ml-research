# Experiment summary (generated)

- Candidates eligible for selection: **14** (timeframe x horizon x model)
- Selected on validation: **LightGBM, M15, horizon 12 bars**, threshold 0.45, volatility filter 0.0
- Validation t-statistic: 0.45
- Test: **9 trades**; gross trading expectancy -0.345 (95% CI -5.467 to 4.778) USD/oz
- Net trading expectancy (mean transaction-cost drag 0.30): -0.642 (95% CI -5.759 to 4.477)
- Break-even cost: -0.345 USD/oz
- Direction permutation test: p = 0.4895; Bonferroni x14: p = 1.0000
- Walk-forward: 2/5 windows with positive net PnL; total 29.83 USD/oz
- Volatility AUC (flat vs. active): 0.630 (95% CI 0.597 to 0.662)
- Direction AUC: 0.480 (95% CI 0.431 to 0.539)
- Against HourLookup (test): log loss 1.0757 vs 1.0796; volatility AUC 0.630 vs 0.623; direction AUC 0.480 vs 0.478
- Sensitivity to the minimum validation trade count: >= 20 trades: LightGBM M15/12 (test 9 trades, net per trade -0.64); >= 50 trades: LogReg H1/24 (test 107 trades, net per trade 1.62); >= 100 trades: LightGBM M5/24 (test 128 trades, net per trade -1.02)

## Conclusion
**No statistical evidence of a net edge** (the confidence interval includes zero or the adjusted p-value is not below 0.05).

Limitations: the block bootstrap does not capture trend differences between train and test, so intervals may be optimistic; one symbol, one broker, one period; Bonferroni is conservative because candidates are correlated.