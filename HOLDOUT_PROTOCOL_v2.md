# Holdout protocol v2: frozen H1/24 LogReg on XAUUSDm

**Status: in force only if all of the following hold.** The annotated tag `v2.2.0` is pushed to GitHub; the tagged commit contains `holdout_v2/` with `lock.json` and `rehearsal.txt`; the message of the tag contains the SHA-256 of `lock.json`; every item of the Pre-Lock Gate (section 10) has passed; and the push happened at least 24 hours before the start time recorded in `holdout_v2/lock.json`. Until then nothing in this document has effect.

It replaces `HOLDOUT_PROTOCOL.md` (tag `v2.1.2`). That holdout was withdrawn before its start time and no result was computed on it (`RESEARCH_LOG.md`, entry 11). Reasons: the evaluator accepted a changed `lock.json`; the `--acknowledge-changes` flag still produced claims after frozen items had changed; the net-edge permutation test used gross results; and the gap rule used information from after entry. The tag `v2.1.2` is not moved or deleted.

## 1. What has already been seen

The export behind `v2.1.1` runs from 2025-07-08 to 2026-12-03. Its test window (2026-09-17 to 2026-12-03) has been examined repeatedly: in v1, v2, exploratory runs and the post-hoc audit of branch `v2.2.0-dev`. The choice of H1/24 LogReg was made with knowledge of that window, so this protocol cannot repair the contamination of the earlier evidence; it only prevents new contamination. On 2026-12-04 a dry-run of `bot.py` computed probabilities on live bars; no profit or loss was computed. No bar after 2026-12-03 has been used in any computation of results.

**What the audit found about this configuration.** Under the corrected (causal) engine the same model and thresholds give, on the examined test window, 126 trades and +0.605 USD/oz net per trade (95% block interval −4.419 to +5.575), against 107 trades and +1.852 under the engine of `v2.1.1`. On validation the same model gives t = −0.34 (91 trades, −0.902) under the corrected engine, against +0.39 when it was selected. If validation alone chose again under the corrected engine, it would pick M15/12 LightGBM (t = 0.24), a configuration whose results depend on the platform. The author keeps H1/24 LogReg because it was fixed before the audit and re-selecting after seeing the test window is exactly what this protocol forbids. The configuration is therefore not supported by validation under the corrected engine, and a rule that is always short earned more on the examined window (+2.358 per trade on 239 trades). **The expected outcome is Inconclusive or Fail.** The holdout is run so that the answer is given by new data under rules fixed in advance, whatever it is.

On the examined window the rehearsal shows that 90% of the 126 trades fall in one regime (falling). Under section 7 such a sample could not pass; this is intended.

## 2. Holdout window

* **Lock time and start.** `lock` records its UTC time. The start (`start_utc` in `holdout_v2/lock.json`) is 00:00 UTC on the first Monday at least 48 hours after that time. The tag must be pushed at least 24 hours before the start. The evaluator checks the date inside the tag against this; that date comes from the author's computer and is a consistency check, not proof.
* Earlier bars are used only to warm up features. No position is carried in.
* **End:** the earlier of the required number of completed trades (section 6) or 24 months after the start (`end_utc`).
* A trade counts only once its full 24-bar window after the signal bar exists in the data, even if it exits earlier. Under the calendar limit, that window must open before `end_utc`.
* If the required number is reached, the sample is the first N completed trades in time order. Later trades are not used.

## 3. Frozen configuration

| Item | Value |
| - | - |
| Symbol and source | `XAUUSDm`, MetaTrader 5, same broker as the original export |
| Model | LogReg (`StandardScaler`, `C=0.1`, `max_iter=1000`), fitted once on the original training split. The file is the one published with tag `v2.1.2`, SHA-256 `7b3f4815a1b5ebd86bb236e1d2f2f037cc642bf32caf10b9c02179aeb17a2de8`, copied unchanged to `holdout_v2/model.joblib`; `lock` refuses any other file |
| Bars and horizon | H1, resampled from complete sets of M5 bars; 24 bars |
| Probability threshold / `rmin` | 0.40 / 0.0 (chosen on validation under the `v2.1.1` engine, not changed) |
| Stop, target, label barrier | 1.414 x ATR each |
| Execution | Bid/Ask engine; per-bar spread; stop assumed first; one position at a time |
| Slippage | 0.05 USD/oz per trade; 0.10 as a sensitivity |
| Commission and swap | 0 in the primary result |
| Gap handling | **Causal, no entry guard** (`causal=True, lookback=0`, recorded in `lock.json`). No signal is dropped because of a break after its bar; the decision at bar `t` uses bars up to `t` only. A position is held through any break and closes after 24 bars of data; a stop or target that a gap passes fills at the first open after the gap. A signal on the last bar before a break is not filled, because the next bar does not follow it and the market was closed at the decision. `backtest.py` implements this rule. In `bot.py` the same behaviour comes from the market-closed and stale-signal checks; that parity has been tested without MetaTrader 5 only. A guard of 24 bars or a block on the last day before the weekend are reported as sensitivities only and are not used for any decision |
| Original data SHA-256 | `26443f5190fc33723d237e0eec55e7c3e5f2dfcaebe8c86e58a74b2dae009b5c` |
| Environment | Python 3.12 or 3.13 with the package versions in `lock.json` (numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, joblib at the time of writing). The evaluator exits if any version differs |

The model is never refitted. LightGBM is not used: its results differ between Linux and Windows through last-bit differences in the features, whereas LogReg H1/24 reproduces on both (section 10).

## 4. Integrity rules for the evaluator

`python evaluate_holdout.py evaluate` stops with exit code 1, prints the reason and computes no result if any of these checks fails:

1. The SHA-256 of `model.joblib`, `model_meta.json`, `rehearsal.txt`, the frozen parameters, the engine settings, every file in the code list (`backtest.py`, `clean.py`, `directional_decomposition.py`, `evaluate_holdout.py`, `experiments.py`, `features.py`, `gap_guard.py`, `labels.py`, `signals.py`) or the package versions differs from `holdout_v2/lock.json`.
2. The tag `v2.2.0` is missing, is not annotated, or its message does not contain `lock.json sha256: <hash>` equal to the SHA-256 of `holdout_v2/lock.json`; or the tag is dated less than 24 hours before the start.
3. `HEAD` is not the tagged commit, a tracked file differs from it, or an untracked file other than the ignored `holdout_v2/runtime/` exists inside `holdout_v2/`. The evaluation is run from `git checkout v2.2.0`.
4. The original export or a recorded dated export no longer matches its SHA-256, or the hash chain of `holdout_v2/runtime/exports.csv` is broken (a row edited, inserted or removed).
5. The end condition is not met, a report already exists, or more than 30 days have passed since the end condition was met.

There is no option to override a failed check; the `--acknowledge-changes` flag is removed. The report and the trade list are written with exclusive-create, so they cannot be overwritten. Any change to sections 3 to 7 ends this holdout and requires a new protocol, a new lock and a new window; the earlier holdout is then recorded as invalid in `RESEARCH_LOG.md`.

Every run of the evaluator appends one line to `holdout_v2/runtime/runs.log` (UTC time, mode, commit, exit code). `count` prints only the number of completed trades and the end-condition status and writes no price result; it is run at most once a month.

A modified evaluator could skip these checks. The defence is that the tag fixes the evaluator's content: anyone can compare its blob hash with the tagged one, or run the tagged copy.

## 5. Primary hypothesis and inference

**Hypothesis:** the frozen configuration has a positive mean net result per trade on the holdout. There is one primary configuration and one primary hypothesis. Everything else is exploratory.

Every inferential statistic uses the **net result per trade after Bid/Ask spread and slippage**, from the same engine and gap rule as section 3. Gross results are reported for description only and never support a claim.

* **Interval:** circular block bootstrap of the mean net result per trade (block of 5 trades, 5,000 resamples, seed 1), 95%.
* **Net direction permutation:** each signal bar receives an independent random direction, the trades are re-simulated with the Bid/Ask engine and per-bar spread (1,000 draws, seed 7), and p is the share of draws whose mean net result is at least the observed one. A test checks that at zero spread and zero slippage it equals the gross version and that with the real spread it is lower.
* **Timing:** the count-preserving permutation (directions shuffled over the strategy's own entries, long and short counts fixed, 1,000 draws, seed 7), on net results.

## 6. Smallest effect of interest and sample size

**δ = 3 USD/oz net per trade.**

This value was first chosen for `v2.1.2` after the earlier result and the sample-size table were known, so it is not independent of that knowledge; no value chosen now could be. The reasons for keeping it: (a) the author's judgement that a smaller margin is consumed by slippage, abnormal moves and cost misestimation; (b) it is about ten times the modelled cost drag of 0.29 USD/oz per trade, which leaves room for spreads wider than modelled and for commission and swap, both set to 0; (c) it is the smallest effect for which the required sample fits in the calendar limit. Effects below 3 USD/oz cannot be resolved by this holdout and remain inconclusive by design.

Figures from `python power_v2.py` (`results/power_v2.csv`): causal-engine trades on the examined window, effective standard deviation 28.6 USD/oz per trade (backed out of the block-bootstrap interval; the plain standard deviation is 25.5), 50.5 trades per month. Normal approximation, two-sided 5% test, 80% power.

| δ (USD/oz) | Completed trades | Months at 50.5 per month |
| - | - | - |
| 2 | 1,608 | 31.9 |
| **3** | **715** | **14.2** |
| 5 | 258 | 5.1 |

**Required completed trades: 720** (715 rounded up). Calendar limit: 24 months. Both figures come from one falling window and may not persist; USD/oz is not scaled to price or volatility.

**Two stages.**

* **Stage 1, execution sanity check** (first 60 opened Demo orders; counts and logs only). `bot.py` writes every decision to `holdout_v2/runtime/exec_log.csv`: bar time, decision time, skip reason, requested price, Bid and Ask at the decision, fill price, latency, return code. `python evaluate_holdout.py stage1` reports the distribution of spread at the decision, adverse slippage against the requested price and latency, the share of fills with slippage above the 0.05 assumed, the share of spreads above twice the median of the research data (0.24 USD/oz), and every skip and failure by reason. It stores no profit or loss. It cannot stop the holdout or change the strategy. If the realised figures are worse than assumed, that is reported next to the Stage 2 result, which then describes the research backtest only.
* **Stage 2, statistical inference** at 720 completed trades or the calendar limit, with the rules of section 7.

There is no early stop for good or bad performance.

## 7. Decision rules

The rules are applied in this order, so exactly one state results.

| State | Condition |
| - | - |
| **Inconclusive** (too few trades) | Fewer than 720 completed trades at the calendar limit |
| **Pass** | 720 trades; the 95% interval lower bound is above 0; the net direction permutation gives p < 0.05; and no single regime holds more than 80% of the trades. If the upper bound is below δ the report adds "effect smaller than δ" |
| **Fail** | 720 trades; not Pass; and the interval upper bound is below δ = 3. This rejects an effect of the size of interest; it does not show that no smaller edge exists |
| **Inconclusive** | Every other case, including an interval that contains both 0 and δ and a sample dominated by one regime |

A claim of timing skill additionally requires a Pass and a net result above the 95th percentile of the count-preserving permutation. The state is reported with the interval, p-values, trade count and regime counts, whatever the sign.

## 8. Regimes and secondary analyses

Regimes: the return from the daily close 20 weekdays earlier to the last daily close before the entry day (UTC). Above +3% is rising, below −3% is falling, otherwise sideways. The cut-offs are a convention. A regime with fewer than 100 strategy trades is reported as untested.

Secondary, descriptive, produced by the same run: long and short split; always long and always short on the same signal bars; the strategy's own entries forced to each side; volatility and direction AUC with block-bootstrap intervals against `HourLookup`; maximum drawdown with the starting equity included, in USD/oz, and net total divided by maximum drawdown; profit factor; sessions; the 0.10 slippage sensitivity; signals not filled before a break and trades held across one.

## 9. Data handling and execution logs

* Export with `python evaluate_holdout.py export`. It saves a new dated file in `holdout_v2/runtime/exports/`, records its SHA-256 and a hash-chain value in `holdout_v2/runtime/exports.csv` and sends no orders. Export at least monthly; one export holds at most about 100,000 M5 bars. Run it while the market is open so the server time offset can be measured.
* **`holdout_v2/runtime/` is ignored by Git.** Exports, the chain, `runs.log`, `exec_log.csv` and the report therefore never move `HEAD` away from the tag, and no file inside the tag changes after it is pushed. The cost is that the exports are not in the repository. Keep a copy of `runtime/`, and send the chain value printed at each export to a third party (for example the supervisor); the chain detects an edited, inserted or removed row but not a deleted last row, and a third-party copy of the value closes that gap.
* The original export is never overwritten. `data.py` refuses to do so once `holdout_v2/lock.json` exists.
* Exports are merged in recorded order. The last, still-forming bar of each export is dropped; where exports disagree, the first recorded version is kept and the number of conflicts is reported.
* Demo orders are separate from the primary result, which comes from the backtest. Profit and loss from Demo is not aggregated before the end condition.
* After the evaluation, copy `report.json` and `trades.csv` from `runtime/` into a new commit on a branch other than the tag, and say so in `RESEARCH_LOG.md`.

## 10. Pre-Lock Gate

Order of work, with nothing changed between steps:

1. Commit all code and documents. The working tree must be clean.
2. `python evaluate_holdout.py rehearse --compare` on Windows against the committed `holdout_v2/rehearsal.txt`, which was produced on Linux. It must print "Identical".
3. `python evaluate_holdout.py lock` (refuses if the rehearsal is missing, failed or made with other code, or if tracked files differ from `HEAD`). It writes `model.joblib`, `model_meta.json`, `lock.json` and `runtime/tag_message.txt`.
4. One commit containing `holdout_v2/` only.
5. `git tag -a v2.2.0 -F holdout_v2\runtime\tag_message.txt`, then `git push origin <branch> v2.2.0`, at least 24 hours before the start time.

Checklist (each item is tested or recorded as stated):

- [x] `pytest` passes, including the independent reference engine on 36,579 trades from seeded random signals, the property tests of the causal entry rule, the bar-count exit, the starting-equity drawdown and the net permutation (zero cost equals gross; real cost is lower).
- [x] Evaluator tamper tests: editing `lock.json`, `model.joblib`, `model_meta.json`, `rehearsal.txt`, a frozen parameter or the evaluator each gives exit 1 and no result; editing and committing `lock.json` after the tag fails against the tag message; `HEAD` away from the tag, a dirty tree, a lightweight tag, a late tag, a stray file, an edited export chain, a second `evaluate`, `evaluate` before the end condition and after 30 days each fail; there is no override option. Two of these checks were removed to confirm that the tests then fail.
- [x] The rehearsal on the examined window reproduces the audit (`v2.1.1` engine: 107 trades, +1.852; causal engine: 126 trades, +0.605, total +76.18, drawdown 368.89, 30 long and 96 short trades, always long −646.45, always short +563.63) in 12 of 12 checks, and stores the digest of the trade list.
- [ ] The rehearsal is identical on Windows (`rehearse --compare`). To be confirmed by the author before the lock.
- [x] `power_v2.py` has recomputed the standard deviation, trade rate and sample size; N = 720 is final.
- [x] `RESEARCH_LOG.md` records the withdrawal of the `v2.1.2` holdout and the engine corrections (entries 11 to 14).
- [ ] The annotated tag contains the SHA-256 of `lock.json` and is pushed at least 24 hours before the start time. To be done at the lock.
- [ ] A Demo run of `bot.py --send` has produced rows in `exec_log.csv` on a real terminal. Not yet exercised; Stage 1 depends on it.

## 11. Limits of this lock

These rules are self-imposed. The code refuses to report before the end condition and after tampering, but the author holds the data and could compute results by other means; the repository cannot prove otherwise. The time of the lock rests on the git history, the hosting service and, if the author sends it, a third-party copy of the SHA-256 of `lock.json`. The exports are outside the repository by design (section 9). The holdout does not repair the earlier contamination, does not add a second data source or broker, and the primary result comes from the backtest, not from filled orders. With about 50 trades a month, N = 720 needs about 14 months, so no holdout result will exist when the MSc applications close; the holdout should be quoted as a prepared protocol, not as evidence. Any deviation is recorded in `RESEARCH_LOG.md` with its date.
