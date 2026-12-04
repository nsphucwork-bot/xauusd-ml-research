# Holdout protocol: frozen H1/24 LogReg on XAUUSDm

> **Status: withdrawn.** This protocol was withdrawn before its start time of 2026-12-07 00:00 UTC. It never took effect, and no holdout result was computed under it. The reasons are in `RESEARCH_LOG.md`, entry 11. The tag `v2.1.2` is not moved; the withdrawal is marked by tag `v2.1.3`. A replacement protocol will be locked under a new tag. The text below is kept unchanged for the record.

This protocol is locked by the annotated tag `v2.1.2`. It is in force only if the tagged commit contains `holdout/` (model files, `lock.json`, `rehearsal.txt` with a passed rehearsal) and the tag is pushed to GitHub before the start time recorded in `holdout/lock.json`. No holdout result exists when it is locked.

Prepared with AI assistance: Claude (Anthropic) drafted this document and wrote the evaluator and its tests. The author chose the smallest effect of interest and its reason, the calendar limit and the gap-handling option, approved the regime definition, and takes responsibility for the locked version.

## 1. What has already been seen

The export behind `v2.1.1` runs from 2025-07-08 to 2026-12-03, and its test window has been examined repeatedly. On 2026-12-04 a dry-run of `bot.py` computed probabilities on live bars. None of this data forms part of the holdout.

## 2. Holdout window

* **Start:** the first H1 bar opening at or after 00:00 UTC on the first Monday after the lock (`start_utc` in `holdout/lock.json`, expected 2026-12-07 00:00 UTC). Earlier bars are used only to warm up features. No position is carried in.
* **End:** the earlier of 554 completed trades or the calendar limit, 24 months after the start (`end_utc`).
* A trade counts only once the full 24-bar window after its signal bar exists in the data, even if it exits earlier. If the calendar limit applies, that whole window must open before `end_utc`.
* If the required number is reached, the sample is the first 554 completed trades in time order. Later trades are not used.

## 3. Frozen configuration

| Item | Value |
| - | - |
| Symbol and source | `XAUUSDm`, MetaTrader 5, same broker as the original export |
| Model | LogReg (`StandardScaler`, `C=0.1`, `max_iter=1000`), fitted once on the original training split and stored in `holdout/model.joblib` |
| Bars and horizon | H1, resampled from complete sets of M5 bars; 24 bars |
| Probability threshold / `rmin` | 0.40 / 0.0 |
| Label barrier (`atr_k`) | 1.414 x ATR |
| Stop and target | 1.414 x ATR each (base value 1.0 scaled by the square root of 24/12) |
| Execution | Bid/Ask engine of `v2.1.1`; per-bar spread; stop assumed first; one position at a time |
| Slippage | 0.05 USD/oz per trade; 0.10 as a sensitivity |
| Commission and swap | 0 in the primary result |
| Original data SHA-256 | `26443f5190fc33723d237e0eec55e7c3e5f2dfcaebe8c86e58a74b2dae009b5c` |

The model is not refitted, and no threshold, feature or rule is changed, during the holdout. `holdout/lock.json` records the SHA-256 of the model files and of the source files that produce the result, the frozen parameters and the package versions. `evaluate_holdout.py` refuses to evaluate if any of these differ, unless the change is explicitly acknowledged, in which case it is listed in the report.

## 4. Primary hypothesis

The frozen configuration has a positive mean net result per trade, in USD per ounce, on the holdout. There is one primary configuration and one primary hypothesis. Every other analysis is exploratory.

## 5. Decision rules

Intervals use a circular block bootstrap of mean net result per trade (block of 5 trades, 5,000 resamples, seed 1).

| Claim | Allowed only if |
| - | - |
| Net edge on the holdout | 554 trades are reached, the 95% interval lower bound is above 0, and the direction permutation test of `experiments.py` (gross result per trade, 1,000 draws, seed 7) gives p < 0.05 |
| Timing skill | A net edge is supported and the net result exceeds the 95th percentile of 1,000 count-preserving direction permutations (seed 7) |
| An effect of 3 USD/oz or larger is not supported | 554 trades are reached and the 95% interval upper bound is below 3 |
| Inconclusive | Neither a net edge nor the absence of a 3 USD/oz effect can be claimed, including every case with fewer than 554 trades |

If more than one of the first three rows applies, all that apply are reported. For example, a result can be positive and still be too small to meet the effect of interest.

## 6. Smallest effect of interest and sample size

**Smallest effect of interest: δ = 3 USD/oz net per trade.**

Author's reason (translated from Vietnamese):

> "Below 3 USD/oz per trade, even if the result is genuinely positive in a statistical sense, the margin is too thin: it is easily eaten up by slippage, abnormal market moves and opportunity cost, especially after the lesson of losing an account in 2023, when my risk management and expectations were not strict enough."

Original:

> "Dưới mức 3 USD/oz mỗi lệnh (kể cả khi kết quả dương thật về mặt thống kê), biên lợi nhuận mỏng quá dễ bị trượt giá/biến động bất thường ngoài thị trường và chi phí cơ hội ăn mòn hết, nhất là sau bài học từng mất tài khoản năm 2023 khi quản trị rủi ro và kỳ vọng chưa đủ chặt."

This is a judgement about economic relevance, not an estimate. It was made after the earlier test result (+1.852) and the table below were known.

| δ (USD/oz) | Required completed trades | Approximate months |
| - | - | - |
| 2 | 1,247 | 29.3 |
| **3 (chosen)** | **554** | **13.0** |
| 5 | 200 | 4.7 |

**Required completed trades: 554. Calendar limit: 24 months from the start.**

The sample size assumes a normal approximation, 80% power, a two-sided 5% test and an effective standard deviation of 25.20 USD/oz taken from one earlier window (`POSTHOC_RISK_POWER.md`). It refers to the interval criterion alone; also requiring the permutation test can only lower the power for a net-edge claim. Volatility and trade frequency during the holdout may differ, and δ in USD/oz is not scaled to the price level or volatility.

Progress may be checked at most once a month with `python evaluate_holdout.py count`. It runs the backtest in memory to count completed trades and neither shows nor stores any price result. If the calendar limit arrives first, the result is reported as inconclusive. There is no early stop for good or bad performance.

## 7. Secondary, descriptive analyses

All are produced by `evaluate_holdout.py` on the same sample.

* Long/short split; always long and always short on the same signal bars; the strategy's own entries forced to each side.
* Volatility and direction AUC with block-bootstrap intervals (block of 96 bars, 500 resamples), against `HourLookup` fitted on the original training split.
* Maximum drawdown on closed trades, profit factor, net result per bar held, sessions, and the 0.10 slippage sensitivity.
* Number of model signals on bars whose holding window contains a flagged gap, counted whether or not a position was open.
* **Regimes.** The return from the daily close 20 weekdays earlier to the last daily close before the entry day (UTC; the daily close is the last H1 close of a Monday-to-Friday date with data). Above +3% is rising, below −3% is falling, otherwise sideways. The cut-offs are a convention, not estimated from data. For each regime: long/short split, always long, always short, forced sides and the count-preserving permutation. A regime with fewer than 100 strategy trades is reported as untested.

**Gap handling.** The `v2.1.1` rule is kept unchanged: a signal is not traded if its 24-bar holding window contains a break of 3 hours or more. This uses information from after entry, and the live path has no equivalent rule. The primary result therefore describes the research backtest, not an executable live record.

## 8. Departures from the earlier outline

Compared with "Future work / stricter protocol" in the README: there is no trial register or multiple-testing correction beyond naming one primary hypothesis on unseen data (step 2); no second broker is included (step 5); Demo execution logging is allowed but not required (step 6); gap handling is not made consistent before freezing (step 7); and no volatility or regime filter is tested (step 8).

## 9. Data handling and execution logs

* Export with `python evaluate_holdout.py export`, which saves a new dated file, records its SHA-256 in `holdout/exports.csv` and sends no orders. Commit that file after each export. Export at least once a month; one export holds at most about 100,000 M5 bars.
* The original export is never overwritten. `data.py` refuses to do so once the lock exists.
* Exports are merged in recorded order. The last, still-forming bar of each export is dropped; where exports disagree about a bar, the first recorded version is kept and the number of conflicts is reported.
* Run the export while the market is open so that the server time offset can be measured.
* Demo execution logs may be inspected for fill quality (requested price, Bid and Ask at the decision, fill price, latency, realised spread, rejections and skipped signals). Profit and loss from them is not aggregated before the end condition. Demo orders are separate from the primary result, which comes from the research backtest.
* Any deviation from this protocol is recorded in `RESEARCH_LOG.md` with its date. A change to section 3, 4, 5 or 6 ends this holdout and requires a new one. The tag is never moved.

## 10. Limits of this lock

These rules are self-imposed. The code refuses to produce a report before the end condition, but the author holds the data and could compute results by other means; the repository cannot prove that this did not happen. The time of the lock rests on the git history and the hosting service, not on an independent registry.
