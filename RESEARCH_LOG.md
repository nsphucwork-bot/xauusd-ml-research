# Research log

Chronological record of the observations that changed the project between v1 (2026-12-03) and v2.1 (2026-12-04). Each entry follows Observation, Investigation, Decision, Impact. Numbers come from `results/` unless stated otherwise.

## 1. The v1 gap filter removed the US session

**Observation.** In v1 the H1/12 dataset had no labelled rows in the New York session, and v1's selected setup was indistinguishable from noise (LightGBM H1/12, 43 test trades, net −1.218, volatility AUC 0.506).

**Investigation.** v1 flagged every missing bar as a gap, and a label window that crosses a gap is discarded. With a 12-hour window, a row between about 10:00 and 21:00 UTC always crosses the daily market break, so only rows starting at 00–09 and 22–23 UTC survive. `controlled_v1_v2.py` reproduces this: 3,874 labelled rows for v1 and 7,216 for v2, with a New York share of 0.0% against 30.8%. At M5/12 the same change moves the share from 32.9% to 34.2%.

**Decision.** v2 only treats breaks of 3 hours or more as gaps (`GAP_MIN_HOURS = 3.0`) and drops resampled bars that lack their full set of M5 sub-bars.

**Impact.** The data coverage problem was real at H1. The v2 README also credited this change for the rise in volatility AUC from 0.506 to 0.605, and the controlled comparison does not support that: on the test rows both variants share, volatility AUC is not higher under v2 (LogReg H1/12 0.558 against 0.530, M5/12 0.578 against 0.578). The shared H1 rows contain no New York bars, so the comparison cannot say how the filter affects prediction in that session.

## 2. From i.i.d. bootstrap to circular block bootstrap

**Observation.** The v1 summary states that its bootstrap treated trades as independent, while labels look up to 24 bars ahead and overlap.

**Investigation.** Overlapping labels make neighbouring rows and trades dependent, so an i.i.d. resample understates sampling variability.

**Decision.** v2 uses circular block bootstrap for the AUC intervals (block of at least 48 rows) and for mean PnL per trade (block of 5 trades).

**Impact.** Intervals are wider and more defensible, but the size of the change was not measured, because the i.i.d. version was not rerun on the same trades. Block bootstrap still does not capture the difference in trend between train and test.

## 3. LightGBM non-determinism and seed sensitivity

**Observation.** The committed v2 results (M5/12, 26 test trades, net +0.227, t = 0.35 on test) were not reproduced by a rerun on identical data in the Linux sandbox, which gave 29 trades and +0.183 for the same configuration, while LogReg results were identical.

**Investigation.** LightGBM was trained with a single seed and without deterministic settings. Training with `deterministic=True`, `force_col_wise=True` and `n_jobs=1` made two full runs byte-identical on one machine. A sweep over seeds 0–19 showed large spread: for M5/12, test net per trade ranged from −1.265 to +0.904 with 20% of seeds positive, and selecting a setup with one seed alone picked six different configurations.

**Decision.** Before the final runs, `PLAN_v2.1.md` fixed the primary LightGBM model as the mean probability of 20 seeds, with thresholds chosen once on the averaged probabilities and no single seed selected.

**Impact.** The M5/12 ensemble gives −0.399 on 262 trades. The exploratory seeds 1–10 had already looked at the test period, so v2.1 is a re-analysis and not new out-of-sample evidence; and because the plan and the first ensemble results were committed together in `dd49106`, git history cannot show that the plan came first.

## 4. Bid/Ask asymmetry in the backtest

**Observation.** The v2 backtest checked stops and targets on Bid prices for both directions and subtracted the spread afterwards. A short position is closed at the Ask, so its stop should trigger earlier and its target later than the Bid series implies.

**Investigation.** `simulate_trade()` now enters buys at Ask and sells at Bid and shifts the exit prices of shorts by the bar spread. A reference simulation written independently from quote series matched 18,233 trades drawn from random signals, and `engine_comparison.py` reproduces the old results exactly in a legacy mode.

**Decision.** The Bid/Ask engine replaced the old one, with slippage of 0.05 USD/oz per trade and 0.10 reported as a sensitivity. The backtest and the live bot now share the bar construction, the `rmin` filter and the model settings.

**Impact.** With signals held fixed, 11 of 18 ML configurations improved, 5 worsened and 2 had no trades, within −0.27 to +0.25 USD/oz, so the old rule was not one-sidedly optimistic as the v2 README stated. The selection changed from LightGBM M15/12 (validation t 0.45, 9 trades) to LogReg H1/24 (t 0.39, 107 trades, net +1.852), because the M15/12 t-statistic fell to 0.24. Neither result has an interval above zero.

## 5. Directional decomposition of H1/24 LogReg

**Observation.** The v2 README suggested that the positive H1/24 result might reflect a long bias in a rising gold market.

**Investigation.** The test window is a fall of 15.6%, and the split by direction shows the profit comes from the 84 short trades (+2.908 per trade) while the 23 long trades lose (−2.005). Permuting directions over the same entries with the same 23/84 split gives a mean of 1.531 against an observed 1.852 (56th percentile, p = 0.441), and an always-short rule earns +2.540.

**Decision.** The statement about a long bias was removed, and the result is described as directional drift in a falling market.

**Impact.** The plan's decision rule 4 (above the 95th percentile of the permutations) is not met.

## 6. Execution evidence and a cross-platform difference

**Observation (execution).** The v2 README described one 0.01-lot Demo order, but its log was not retained, so none of its values are reproduced in v2.1. On 2026-12-04 a dry-run of `bot.py` on an MT5 Demo account (`XAUUSDm`, H1) connected, computed probabilities and skipped a SELL signal as stale (484 s after the bar close, limit 120 s).

**Observation (platform).** On Windows (Python 3.12.0) all tests pass and LogReg H1/24 reproduces exactly (107 trades, +1.8520, live replay agreement 100%). LightGBM M15/12 does not: 10 trades and +0.1791 instead of 9 and −0.3953. In the controlled comparison the M5/12 LightGBM validation selection picked `rmin` = 8.0 instead of 0.0.

**Investigation.** `platform_check.py` shows identical labels, identical LogReg probabilities and identical features after rounding to 10 decimals on both machines, but the exact feature arrays differ. The column sums differ only in `vol_20` (7.11e-15) and `vol_ratio` (3.64e-12). Row by row, 3,286 `vol_ratio` values, 240 `vol_20` values, 1,084 `hour_sin` and 444 `hour_cos` values, and 4 rows of each `ret_*` feature differ in the last bits (largest absolute difference 2.6e-13, largest relative difference 1.6e-10). LightGBM seed 0 grows its first tree with the same feature and threshold on both machines, yet the test probabilities differ (hash `5bad20f9...` on Linux, `f6bf17df...` on Windows). With the inputs rounded to 10 decimals both machines produce the same probabilities (`fde55406...`, best iteration 55). The decisive test fitted the full 20-seed M15/12 pipeline on Linux using the feature file exported from Windows: it selected the same threshold and `rmin` and returned 10 test trades with net +0.1791, exactly the Windows result, while the Linux features give 9 trades and −0.3953. The cause is therefore the last-bit differences in the features, not the LightGBM library or the operating system alone. A shift of one unit in the last place applied to half the entries of two columns did not change the predictions in an earlier Linux test, so only some differences move a split, and the model's output is discontinuous in its inputs.

**Decision.** LightGBM results are reported as platform-specific, and the Windows run is not committed over the Linux results. The ensemble of 20 seeds reduces seed variance but does not remove this sensitivity, since every seed sees the same perturbed features.

**Impact.** The Windows grid differs from the Linux grid in LightGBM rows only (for example M5/12 selects `rmin` = 8.0 with 219 test trades and net −0.333, against `rmin` = 0.0, 262 trades and −0.399; M15/12 gives 10 trades and +0.179 against 9 and −0.395). EMA cross and LogReg rows are identical, and the configuration selected on validation is LogReg H1/24 on both machines. The M5/12 difference was not re-tested with the Windows features, so its cause is assumed to be the same but unconfirmed. Differences of this size in a 9-trade result show that LightGBM figures from small trade counts should not be interpreted. The dry-run shows connection and the staleness guard only; no order, fill, slippage or latency was observed.

## 7. Test-set contamination, thin samples and directional exposure

**Observation.** Final review of the v2.1 documentation showed that the limits on inference needed to be stated together: the test window had been examined repeatedly, several configurations rest on few trades, and the selected result is exposed to the direction of a falling market.

**Investigation.** The window was seen in v1, v2 and the exploratory runs listed in `PLAN_v2.1.md`, including a Long/Short split of H1/24 LogReg. The plan and the first ensemble results were committed together in `dd49106`. M15/6 LightGBM, M15/12 LightGBM and H1/6 LogReg have 7, 9 and 28 test trades. H1/24 LogReg has 107 trades (84 short at +2.908, 23 long at −2.005) while gold fell 15.6%. The count-preserving direction permutation places the observed 1.852 at the 56th percentile (p = 0.441); always-short earns +2.540 on 192 trades.

**Decision.** v2.1 is described as a disciplined re-analysis, not new out-of-sample evidence. The H1/24 LogReg figure is not presented as evidence of timing skill or a durable edge. A stricter protocol (untouched holdout, trial register, pre-specified sample requirement, regime tests) is set out in the README as future work.

**Impact.** Claims are narrowed; reported results are unchanged. Performance in sideways or rising markets remains untested. The proposed protocol has not been executed.

## 8. Limits of the execution evidence and the data source

**Observation.** The backtest has not been checked against measured fills, and all results depend on a single data source.

**Investigation.** The data are one export of 100,000 M5 bars of `XAUUSDm` from one broker (2025-07-08 to 2026-12-03). The only verified live-side evidence is the 2026-12-04 dry-run, which skipped a SELL signal as stale (484 s after the bar close, limit 120 s). No order was sent. Gap skipping in the backtest uses information from after entry; no equivalent rule was identified in the live path.

**Decision.** The spread and 0.05 USD/oz slippage figures are treated as unvalidated assumptions. The dry-run is cited only as evidence of connection and of the staleness guard. Demo execution logging, a second data source and consistent gap handling are listed as future work.

**Impact.** No claim of executability, measured slippage or latency, or generalisation across brokers is made. The effect of the gap-handling difference has not been measured.

## 9. Documentation corrections after final review and tag history

**Observation.** A review after release `v2.1.0` found four inaccuracies: the "Selected on validation" row for v2 in the README table gave a reconstructed result (M15/12 LightGBM, 9 trades, −0.642) in place of the committed one; the session breakdown omitted the Late session (2 trades, −6.73); the AI statement credited the author with work done by Claude and called the plan pre-registered; and the forecast AUCs of the selected model were not reported in the Summary.

**Investigation.** The committed v2 result is LightGBM M5/12 with seed 42: 26 test trades, net +0.227, validation t = 1.44 (`results/chosen.json` at tag `v2`). The −0.642 is the `v2_test_net` column of `results/engine_comparison.csv` for the 20-seed ensemble under the old Bid-only rule, where M15/12 LightGBM had the highest validation t-statistic (0.45). `results/summary.md` gives H1/24 LogReg volatility AUC 0.475 (0.400 to 0.573) against 0.526 for `HourLookup`, and direction AUC 0.514 (0.412 to 0.637). `results/session_breakdown.csv` lists Late (21–24 UTC) with 2 trades. The plan and the first ensemble results were committed together in `dd49106`.

**Decision.** The README table is relabelled and the reconstruction is explained in the text; the Late session and the H1/24 AUCs are added; the AI statement is rewritten from the author's own account of who did what; "pre-registered plan" is replaced by "analysis plan". `platform_check.py` is added to the repository as the script used to produce the platform comparison. Tag history: `v2.1.0` was first created on `df9bd96`, then moved to `3b3a7aa` (README note on the two permutation tests) and to `3afdc12` (limitations and protocol). A short-lived tag `v2.1` (same name as the branch) was created and deleted before that. Published tags are not moved again; further corrections use `v2.1.1` or later.

**Limits of the platform check.** `platform_check.py` reproduces the label, feature and LogReg hashes, the column sums, and the seed-0 first-tree and probability hashes with and without rounding. It does not reproduce the row-by-row difference counts, the 20-seed refit on Linux with the features exported from Windows, or the one-unit-in-the-last-place test described in entry 6. Those results come from ad hoc scripts that are not in the repository and cannot be re-derived from it.

**Impact.** No result changed. Tag `v2.1.0` does not point to the final text of this correction. The reconstructed old-rule figures remain in the README, labelled as such.

## 10. Post-hoc risk and power, and a pre-specified holdout

**Observation.** The examined test window can provide no new evidence, and release `v2.1.1` reported neither the strategy's risk against a benchmark nor the sample size a future test would need.

**Investigation.** Post-hoc, from committed result files only (`posthoc_risk_power.py`): on the test window the strategy's total net result of +198.2 USD/oz is smaller than its maximum drawdown of 235.4, and the always-short rule earned +487.7 with a drawdown of 198.5. With an effective standard deviation of about 25.2 USD/oz per trade, 80% power in a two-sided 5% test needs about 554 trades for a net effect of 3 USD/oz and about 200 for 5.

**Decision.** `HOLDOUT_PROTOCOL.md` freezes the H1/24 LogReg configuration, one primary hypothesis, a smallest effect of interest of 3 USD/oz (chosen by the author, with the reason recorded there, after the earlier result and the sample-size table were known), 554 completed trades, a 24-month calendar limit and the decision rules. The `v2.1.1` gap rule is kept, which departs from step 7 of the README outline; the other departures are listed in the protocol. `evaluate_holdout.py` refuses to report before the end condition and has a mode that only counts completed trades. Before the lock it must reproduce the committed test-window results (`holdout/rehearsal.txt`). `data.py` now refuses to overwrite the original export once the lock exists.

**Impact.** No earlier result changed. No holdout result exists at the lock. The protocol is a self-imposed rule and does not repair the contamination of the earlier test window.

## 11. Withdrawal of the v2.1.2 holdout

**Observation.** Before the start time of the holdout locked with `v2.1.2` (2026-12-07 00:00 UTC), a review of the evaluator and the protocol found four defects in how its result would be produced and checked.

**Investigation.** (1) `evaluate_holdout.py` writes a report after frozen items have changed when `--acknowledge-changes` is given; the changes are listed in the report but the claims are still produced. (2) `changes_since_lock` compares the current code and parameters with `holdout/lock.json`, and nothing anchors `lock.json` itself, so a changed lock file is not detected. (3) The net-edge claim relies on `experiments.perm_test`, which runs the backtest with zero cost and therefore without spread; only the count-preserving permutation uses net results. (4) The gap rule uses information from after entry: `labels.py` drops rows whose label window crosses a break of 3 hours or more, and `run_backtest` skips trades whose holding window crosses one, while the live path has no equivalent. No bar after 2026-12-03 has been used in any calculation of results; the only use of later data was the dry-run of 2026-12-04, which computed probabilities and no profit or loss (author's statement).

**Decision.** The holdout is withdrawn. Tag `v2.1.2` stays where it is, and tag `v2.1.3` marks this documentation-only withdrawal. The `holdout/` files are kept for the record and marked as withdrawn. A replacement protocol will be locked under a new tag after the engine corrections on branch `v2.2.0-dev` have been audited against `v2.1.1`.

**Impact.** No earlier result changed and no holdout data was consumed. The window that would have started on 2026-12-07 does not exist; a new window will start after the new lock. Other defects found in the same review (walk-forward folds overlapping the validation window, maximum drawdown ignoring the starting equity, a wall-clock exit in the live executor, a missing reference-engine script) will be logged with the audit.

## 12. Forward-looking gap rule and the causal engine (post-hoc audit)

**Observation.** Entry 8 listed the gap rule as inconsistent between backtest and live path. Writing a causal replacement showed that the leak is larger than the trade skip in `run_backtest`: it also sits in the choice of rows.

**Investigation.** `labels.py` drops every row whose label window crosses a break of 3 hours or more, and `prepare()` keeps only labelled rows, so no signal exists on bars that precede a break; `run_backtest` then skipped trades crossing a break, which is redundant on those rows. In the H1/24 test window 1,249 rows have valid features and 941 are labelled. `python audit_v220.py` evaluates the same fitted models under both engines (post-hoc, descriptive). Its v2.1.1 columns reproduce `results/experiment_table.csv` exactly (maximum net difference 0, equal trade counts). The causal engine (`run_backtest(..., causal=True)`, `gap_guard.py`) trades every row with valid features, holds positions through breaks (stops and targets passed by a gap fill at the first open after it), and does not fill a signal on the last bar before a break, because the next bar does not follow it and the live bot sees a stale tick. A pre-signal guard (`lookback`) exists and is set to 0.

**Decision.** The causal option is added next to the v2.1 rule, which stays the default until the evaluator and the live path are switched. Models, thresholds and the selection rule are not changed, and `results/` from the v2.1.1 pipeline is not regenerated. New files: `results/audit_v211_vs_v220.csv` (all candidates), `results/audit_h1_24_logreg.csv` and `results/audit_walk_forward.csv`.

**Impact.** H1/24 LogReg on the test window, same model and thresholds: 107 trades and +1.852 USD/oz (95% interval −3.001 to +6.550) become 126 trades and +0.605 (−4.419 to +5.575); total net 198.2 becomes 76.2; maximum drawdown 235.4 becomes 368.9; net over drawdown 0.84 becomes 0.21. Long trades: 23 at −2.005 become 30 at −1.818; short trades: 84 at +2.908 become 96 at +1.362. On validation the same model goes from 67 trades, +1.215 and t = 0.39 to 91 trades, −0.902 and t = −0.34, so under the causal engine validation alone would select M15/12 LightGBM (t = 0.24; 8 test trades, +0.896, platform-dependent) and not H1/24 LogReg. The frozen model stays H1/24 LogReg by an earlier decision, not because the corrected engine supports it. Always short goes from 192 trades, +2.540, total +487.7, drawdown 198.5 to 239 trades, +2.358, total +563.6, drawdown 222.4. The conclusion of no demonstrated edge stands and is weaker. The 284 added rows are mostly signals before weekends.

## 13. Other defects found in review

**Observation.** The same review found four further defects: walk-forward folds overlapping the validation window, a maximum drawdown that ignores the starting equity, a live executor that closes by wall-clock time, and a missing reference script for the engine check in entry 4.

**Investigation.** (1) Folds 3 and 4 of the walk-forward cover 100.0% and 46.1% of the validation window of the main split; folds 1, 2 and 5 cover 0%. Each fold's model is fitted on earlier data only, so the problem is that the configuration was chosen using performance in those periods. With folds inside the test window only, H1/24 LogReg is positive in 2 of 5 folds with a total of −17.8 USD/oz on 80 trades, against 4 of 5 and +301.2 on 235 trades in the v2.1 layout (v2.1.1 engine; folds hold 6 to 24 trades). (2) `metrics` computed the running peak from the first trade, so a loss before the first new high was not drawdown; for H1/24 LogReg on test the maximum drawdown is 235.41 either way. (3) `executor.close_if_expired` compared clock time with the horizon, while the backtest exits after the horizon in bars; 26 of 107 test trades contain a break of 1.5 to 3 hours in their holding window. (4) The script behind the 18,233 reference trades is neither in the repository nor otherwise available, so that count cannot be reproduced.

**Decision.** `metrics(trades, initial_capital)` includes the starting point and reports `max_dd_pct` and `net_over_maxdd`. `walk_forward_oos` runs folds inside the test window, `fold_overlap` reports the overlap, and the old layout is kept for comparison. `signals.bars_closed_since` counts closed bars since entry without the forming bar, and the executor closes when the count reaches the horizon. `tests/reference_engine.py` simulates trades from explicit Bid and Ask series without importing `backtest.py`, and `tests/test_reference_engine.py` compares it with the engine on 36,579 trades from seeded random signals; mutating the engine makes it fail. Existing tests are not moved.

**Impact.** No published result changes through items 2 to 4. Statements that cite 4 of 5 positive windows and +301.2 USD/oz describe a walk-forward that is not independent of the selection. The executor change has been tested only without MetaTrader 5 and has not been exercised against a terminal.

## 14. Hardened evaluator and replacement protocol (`HOLDOUT_PROTOCOL_v2.md`)

**Observation.** After the engine audit (entries 12 and 13) the holdout of `v2.1.2` could not be reused. Its evaluator accepted a changed `lock.json`, could report after frozen items changed, tested direction on gross results and used the forward-looking gap rule. The audit also showed that the frozen configuration is no longer supported by validation (t = −0.34 under the causal engine, against +0.39 at selection).

**Investigation.** The replacement was written so that each failure mode of `v2.1.2` is closed by a check that a test breaks on purpose: `lock.json` is anchored by its SHA-256 in the message of the annotated tag `v2.2.0`; `HEAD` must be the tagged commit with no tracked change; exports, the hash chain, `runs.log`, the Stage 1 execution log and the report live in `holdout_v2/runtime/`, which Git ignores, so nothing inside the tag changes after the push; the report is written with exclusive-create; evaluation is refused before the end condition, a second time, and more than 30 days after the end condition. The net direction permutation re-simulates random directions with the Bid/Ask engine; at zero cost it equals the gross test (tested). Decision rules were reordered so that Pass, Fail and Inconclusive cannot overlap; the draft sentence that Pass and Fail cannot both apply was wrong for an interval such as 0.5 to 2.5 and was replaced by an ordered rule. A regime holding more than 80% of the trades prevents a Pass; on the examined window 90% of the 126 trades fall in one regime. `power_v2.py` gives an effective standard deviation of 28.6 USD/oz, 50.5 trades a month and 715 trades for 3 USD/oz at 80% power (1,608 for 2 and 258 for 5). The 25 trades that the causal engine adds on the examined window lose 83.2 USD/oz in total, 6 old trades (+38.8) drop out and 101 are identical. Removing two of the new checks (the tag SHA-256 and the tagged-commit check) made the corresponding tests fail.

**Decision.** The author kept H1/24 LogReg and the model file fixed with `v2.1.2` (SHA-256 `7b3f4815...`), the causal engine without an entry guard, δ = 3 USD/oz and N = 720, and added three requirements: `rehearsal.txt` is finished before the lock and the order is rehearsal, lock, one commit, annotated tag, with no file changed afterwards; monthly exports stay out of the tagged tree; Stage 1 logs the realised spread, slippage and delay of the first 60 Demo orders. The protocol states that the configuration is not supported by validation and that the expected outcome is Inconclusive or Fail.

**Impact.** No earlier result changed. No holdout result exists and none can exist before the MSc applications close (720 trades take about 14 months). The protocol takes effect only with tag `v2.2.0`. Not yet done: the rehearsal on Windows, the lock, and any run of `bot.py --send` that fills `exec_log.csv` on a real terminal.

## Use of AI tools

The research question was formed by the repository author together with Gemini (Google), starting from the author's own question whether machine learning can help a trader decide better. The author set the goals and decision criteria in `PLAN_v2.1.md` (net expectancy after Bid/Ask spread and slippage, block-bootstrap intervals, permutation tests, seed sensitivity and a minimum number of trades) and approved the plan; AI tools, including Claude, helped to draft and structure the document and to critique it. The author ran all Windows and MetaTrader 5 checks and noticed that LightGBM results on Windows differed from those on Linux. Claude (Anthropic) wrote `platform_check.py` and the diagnosis that traced the difference to last-bit floating-point differences in the features, including the refit on Linux with features exported from Windows. Claude also implemented much of the v2.1 code, including the Bid/Ask engine, the engine-comparison, decomposition and gap-filter experiments and their tests, and assisted with refactoring, Linux sandbox verification and documentation drafts, recorded via `Co-Authored-By` trailers on commits from `dd49106` onward. The author reviewed and edited the documentation, cross-checked it against Gemini and GPT, and takes responsibility for the reported conclusions. Steps 0 and 1 were committed together in `dd49106`, whose message says "pre-register", so git history cannot show that the plan preceded the first seed results; this repository therefore calls it an analysis plan, not a pre-registration.

For `v2.1.2`, Claude wrote the post-hoc risk and power analysis, drafted `HOLDOUT_PROTOCOL.md` and the accompanying documentation, and wrote `evaluate_holdout.py`, its tests and the overwrite guard in `data.py`. Claude also proposed the options for the effect size, the calendar limit and gap handling, and the regime cut-offs. The author chose an effect size of 3 USD/oz and wrote the reason for it, set the 24-month limit, kept the existing gap rule and approved the regime definition.
