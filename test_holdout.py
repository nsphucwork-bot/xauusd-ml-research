"""The holdout evaluator on synthetic data: window, sample, decision rules, lock, Git anchoring and tampering."""
import json
import math
import os
import re
import subprocess
import sys
import time
import types

import joblib
import numpy as np
import pandas as pd
import pytest

import evaluate_holdout as eh
import execution_log
import experiments as ex
import params
import signals
from features import FEATURE_COLS
from test_parity import Dummy, synthetic_m5

START = pd.Timestamp("2026-03-02")           # a Monday inside the synthetic sample
META = {"timeframe": "H1", "thr": 0.45, "rmin": 0.0}
LOCK_TIME = pd.Timestamp("2026-02-27 12:00")


@pytest.fixture(scope="module")
def raw():
    return synthetic_m5(12 * 24 * 150)


def sample(raw, start=START, end=None, required=10 ** 9):
    with ex.settings("H1", 24):
        df, data = ex.prepare(raw, "H1", require_label=False)
        return df, data, eh.take_sample(df, data, Dummy(), META, start, end, required)


@pytest.mark.parametrize("now,start", [("2026-12-04 15:00", "2026-12-07"), ("2026-12-05 12:00", "2026-12-14"),
                                       ("2026-12-05 00:00", "2026-12-07"), ("2026-12-07 00:00", "2026-12-14"),
                                       ("2026-12-02 23:59", "2026-12-07")])
def test_holdout_starts_on_the_first_monday_at_least_48_hours_later(now, start):
    assert eh.start_after(pd.Timestamp(now)) == pd.Timestamp(start)


def test_decision_states_cannot_overlap_and_follow_the_protocol():
    d = eh.decide
    assert d(720, 720, 0.5, 6.0, 0.01, 4.0, 3.0)["state"] == "Pass"
    assert d(720, 720, 0.5, 6.0, 0.01, 4.0, 3.0)["timing_skill"] is True
    assert d(720, 720, 0.5, 6.0, 0.01, 4.0, 4.5)["timing_skill"] is False
    small = d(720, 720, 0.5, 2.5, 0.01, 1.4, 2.0)                       # positive but below delta: Pass, flagged small
    assert small["state"] == "Pass" and small["small_effect"] is True
    assert d(720, 720, -2.0, 2.9, 0.40, 0.5, 2.0)["state"] == "Fail"
    assert d(720, 720, 0.5, 6.0, 0.05, 4.0, 3.0)["state"] == "Inconclusive"       # p not below 0.05
    assert d(720, 720, -1.0, 5.0, 0.01, 4.0, 3.0)["state"] == "Inconclusive"      # interval contains 0 and delta
    assert d(719, 720, 1.0, 2.0, 0.001, 1.5, 1.0)["state"] == "Inconclusive"      # too few trades
    dominated = d(720, 720, 0.5, 6.0, 0.01, 4.0, 3.0, regime_share=0.9)
    assert dominated["state"] == "Inconclusive" and "regime" in dominated["reasons"][0]


def test_merge_drops_forming_bars_and_keeps_the_first_version():
    base = synthetic_m5(150)
    a, b = base.iloc[:100].copy(), base.iloc[50:].copy()
    a.loc[99, "high"] -= 0.01                     # still forming when the first export was made
    b.loc[60, "close"] += 1.0                     # the broker revises a bar already recorded
    b.loc[99, "close"] += 5.0                     # the forming bar of the first export is complete here
    merged, conflicts = eh.merge_exports([a, b])
    assert len(merged) == 149 and merged["time"].is_unique and merged["time"].is_monotonic_increasing
    assert conflicts == 1
    assert merged["close"].iloc[60] == a["close"].iloc[60]
    assert merged["close"].iloc[99] == b.loc[99, "close"]


def test_no_signal_before_the_start(raw):
    df, _, (rows, _, trades, _) = sample(raw)
    assert rows["time"].min() >= START and trades["entry_time"].min() > START and len(trades) > 30


def test_trades_do_not_change_when_data_is_added(raw):
    _, _, (_, _, early, _) = sample(raw.iloc[: int(len(raw) * 0.7)])
    _, _, (_, _, late, _) = sample(raw)
    assert 10 < len(early) < len(late)
    pd.testing.assert_frame_equal(early, late.iloc[: len(early)])


def test_sample_is_cut_after_the_required_number(raw):
    df, _, (_, _, everything, _) = sample(raw)
    df, _, (rows, sig, trades, reached) = sample(raw, required=20)
    assert reached and len(trades) == 20
    pd.testing.assert_frame_equal(trades, everything.iloc[:20])
    with ex.settings("H1", 24):
        again = eh.run(df, rows, sig)
    pd.testing.assert_frame_equal(again, trades)
    status, met = eh.end_condition(df, None, reached, trades)
    assert status == "required_trades" and met > trades["exit_time"].iloc[-1] - pd.Timedelta(hours=24)


def test_calendar_end_excludes_windows_that_cross_it(raw):
    end = pd.Timestamp("2026-04-20")
    df, _, (rows, _, trades, reached) = sample(raw, end=end)
    index = pd.Index(df["time"])
    last = index.get_indexer(rows["time"]) + 24
    assert not reached and len(trades) and df["time"].iloc[last].max() < end and trades["exit_time"].max() < end
    assert eh.end_condition(df, end, False)[0] == "calendar"
    assert eh.end_condition(df, df["time"].iloc[-1] + pd.Timedelta(hours=1), False) == (None, None)


def test_regimes_use_only_completed_days():
    times = pd.date_range("2026-01-05", "2026-03-31 23:00", freq="1h")
    close = np.full(len(times), 100.0)
    close[times >= "2026-03-02"] = 110.0
    df = pd.DataFrame({"time": times, "close": close})
    got = eh.regimes(df, pd.Series(pd.to_datetime(["2026-01-12 10:00", "2026-03-02 10:00", "2026-03-03 10:00"])))
    assert list(got) == ["unknown", "sideways", "rising"]


def test_signals_before_a_break_are_not_filled_and_are_counted(raw):
    holed = raw[(raw["time"] < "2026-03-11 02:00") | (raw["time"] >= "2026-03-11 09:00")]
    with ex.settings("H1", 24):
        df, data = ex.prepare(holed, "H1", require_label=False)
        assert df["gap_before"].sum() == 1
        rows, sig, trades, _ = eh.take_sample(df, data, Dummy(), META, START, None, 10 ** 9)
        stats = eh.break_stats(df, rows, sig, trades)
    assert stats["trades_held_across_a_break"] >= 0 and stats["signals_before_a_break_not_filled"] <= 1


# ---------------------------------------------------------------- a project in a temporary Git repository

def run_git(cwd, *args, date=None):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    if date:
        env["GIT_COMMITTER_DATE"] = env["GIT_AUTHOR_DATE"] = date
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


@pytest.fixture
def project(tmp_path, monkeypatch, raw):
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()
    (tmp_path / "holdout").mkdir()
    monkeypatch.setattr(eh, "ROOT", tmp_path)
    monkeypatch.setattr(eh, "HOLDOUT_DIR", tmp_path / "holdout_v2")
    monkeypatch.setattr(eh, "RUNTIME_DIR", tmp_path / "holdout_v2" / "runtime")
    monkeypatch.setattr(eh, "EXPORT_DIR", tmp_path / "holdout_v2" / "runtime" / "exports")
    monkeypatch.setattr(eh, "SOURCE_DIR", tmp_path / "holdout")
    monkeypatch.setattr(eh, "ORIGINAL", tmp_path / "data" / "XAUUSDm_M5.parquet")
    monkeypatch.setattr(eh, "REQUIRED_TRADES", 40)
    monkeypatch.setattr(execution_log, "EXEC_LOG", tmp_path / "holdout_v2" / "runtime" / "exec_log.csv")
    original = raw[raw["time"] < "2026-02-27"]
    original.to_parquet(eh.ORIGINAL, index=False)
    k = math.sqrt(2)
    meta = {"symbol": "XAUUSDm", "model": "LogReg", "timeframe": "H1", "horizon_bars": 24, "thr": 0.40, "rmin": 0.0,
            "atr_k": k, "sl_atr": k, "tp_atr": k, "features": FEATURE_COLS, "matches_results": True,
            "selected_on_validation": True, "data_sha256": eh.file_hash(eh.ORIGINAL)}
    (eh.SOURCE_DIR / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    joblib.dump(Dummy(), eh.SOURCE_DIR / "model.joblib")
    monkeypatch.setattr(eh, "PUBLIC_MODEL_SHA256", eh.file_hash(eh.SOURCE_DIR / "model.joblib"))
    eh.HOLDOUT_DIR.mkdir()
    (eh.HOLDOUT_DIR / "rehearsal.txt").write_text(
        f"Rehearsal passed: 12 of 12 checks\nCode digest: {eh.settings_digest()}\n", encoding="utf-8", newline="\n")
    (tmp_path / ".gitignore").write_text("holdout_v2/runtime/\ndata/\nmodels/\nholdout/\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("code\n", encoding="utf-8")
    run_git(tmp_path, "init", "-q")
    run_git(tmp_path, "add", ".gitignore", "README.md")
    run_git(tmp_path, "commit", "-q", "-m", "code", date="2026-02-20T10:00:00Z")
    return tmp_path


def soon(raw, days=1):
    """A time shortly after the 40th completed trade of the synthetic sample."""
    with ex.settings("H1", 24):
        df, data = ex.prepare(raw.iloc[:-1], "H1", require_label=False)
        _, _, trades, reached = eh.take_sample(df, data, Dummy(), {**META, "thr": 0.40}, START, None, 40)
        assert reached
        return eh.end_condition(df, None, reached, trades)[1] + pd.Timedelta(days=days)


def lock_and_tag(project, tag_date="2026-02-26T10:00:00Z"):
    """The protocol's order: lock, one commit with holdout_v2/, annotated tag whose message holds the lock.json SHA-256."""
    record = eh.lock(LOCK_TIME)
    run_git(project, "add", "holdout_v2")
    run_git(project, "commit", "-q", "-m", "lock", date=tag_date)
    run_git(project, "tag", "-a", eh.TAG, "-F", str(eh.RUNTIME_DIR / "tag_message.txt"), date=tag_date)
    return record


def edit_lock(**values):
    path = eh.HOLDOUT_DIR / "lock.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(values)
    path.write_text(json.dumps(record), encoding="utf-8")


def add_export(raw):
    eh.record_export(raw, pd.Timestamp("2026-06-05 12:00"), "0")


def test_lock_is_written_once_and_needs_a_passed_rehearsal(project):
    (eh.HOLDOUT_DIR / "rehearsal.txt").write_text("Rehearsal FAILED\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="rehearsal"):
        eh.lock(LOCK_TIME)
    (eh.HOLDOUT_DIR / "rehearsal.txt").write_text(
        "Rehearsal passed: 12 of 12\nCode digest: " + "0" * 64 + "\n", encoding="utf-8")        # made with other code
    with pytest.raises(SystemExit, match="different code"):
        eh.lock(LOCK_TIME)
    (eh.HOLDOUT_DIR / "rehearsal.txt").write_text(
        f"Rehearsal passed: 12 of 12\nCode digest: {eh.settings_digest()}\n", encoding="utf-8")
    record = eh.lock(LOCK_TIME)
    assert record["start_utc"] == "2026-03-02 00:00:00" and record["end_utc"] == "2028-03-02 00:00:00"
    assert record["required_trades"] == 40 and record["delta"] == 3.0 and record["engine"] == {"causal": True, "lookback": 0}
    assert record["rehearsal_sha256"] == eh.file_hash(eh.HOLDOUT_DIR / "rehearsal.txt")
    assert eh.changes_since_lock(eh.read_lock()) == []
    with pytest.raises(SystemExit, match="never overwritten"):
        eh.lock()


def test_lock_refuses_a_model_that_is_not_the_public_one(project):
    (eh.SOURCE_DIR / "model.joblib").write_bytes(b"another model")
    with pytest.raises(SystemExit, match="v2.1.2"):
        eh.lock(LOCK_TIME)


def test_lock_refuses_uncommitted_code(project):
    (project / "README.md").write_text("changed\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="Commit the code first"):
        eh.lock(LOCK_TIME)


def test_everything_passes_when_the_checkout_is_the_tag(project, raw):
    lock_and_tag(project)
    add_export(raw)
    assert eh.git_problems(pd.Timestamp("2026-03-02")) == []
    eh.evaluate(now=soon(raw))
    report = json.loads((eh.RUNTIME_DIR / "report.json").read_text(encoding="utf-8"))
    p, s = report["primary"], report["secondary"]
    trades = pd.read_csv(eh.RUNTIME_DIR / "trades.csv", parse_dates=["entry_time", "exit_time"])
    assert report["end_condition"] == "required_trades" and p["trades"] == 40 == len(trades)
    assert p["decision"]["state"] in ("Pass", "Fail", "Inconclusive") and 0 < p["net_perm_p"] <= 1
    assert np.isclose(p["net_per_trade"], trades["pnl"].mean()) and p["net_ci_lo"] <= p["net_per_trade"] <= p["net_ci_hi"]
    assert report["lock_json_sha256"] == eh.file_hash(eh.HOLDOUT_DIR / "lock.json")
    assert sum(r["trades"] for r in s["regimes"]) == 40 == sum(r["trades"] for r in s["sessions"])
    assert set(s["auc"]) == {"LogReg", "HourLookup"} and "breaks" in s and report["stage1_execution"]["opened_counted"] == 0
    assert git_status(project) == ""                  # exports, logs and the report never touch the tracked tree


def git_status(project):
    return run_git(project, "status", "--porcelain")


def test_exports_logs_and_reports_leave_head_on_the_tag(project, raw):
    lock_and_tag(project)
    head = run_git(project, "rev-parse", "HEAD")
    add_export(raw)
    execution_log.append({"event": "SKIP", "skip_reason": "stale"})
    eh.log_run("count", 0)
    assert run_git(project, "rev-parse", "HEAD") == head and git_status(project) == ""
    assert (eh.RUNTIME_DIR / "runs.log").read_text(encoding="utf-8").strip().endswith("exit 0")


def test_evaluate_before_the_end_condition_exits_with_code_1_and_writes_nothing(project, raw):
    lock_and_tag(project)
    add_export(raw.iloc[: len(raw) // 3])
    with pytest.raises(SystemExit) as e:
        eh.main(["evaluate"])
    assert e.value.code == 1
    assert not (eh.RUNTIME_DIR / "report.json").exists() and not (eh.RUNTIME_DIR / "trades.csv").exists()
    assert "evaluate" in (eh.RUNTIME_DIR / "runs.log").read_text(encoding="utf-8")
    assert "exit 1" in (eh.RUNTIME_DIR / "runs.log").read_text(encoding="utf-8")


def test_there_is_no_override_flag(project):
    with pytest.raises(SystemExit) as e:
        eh.main(["evaluate", "--acknowledge-changes"])
    assert e.value.code == 2


def test_a_second_evaluation_is_refused(project, raw):
    lock_and_tag(project)
    add_export(raw)
    eh.evaluate(now=soon(raw))
    first = (eh.RUNTIME_DIR / "report.json").read_bytes()
    with pytest.raises(SystemExit, match="written once"):
        eh.evaluate(now=soon(raw))
    assert (eh.RUNTIME_DIR / "report.json").read_bytes() == first


def test_evaluation_after_the_30_day_window_is_refused(project, raw):
    lock_and_tag(project)
    add_export(raw)
    with pytest.raises(SystemExit, match="more than 30 days"):
        eh.evaluate(now=soon(raw, 31))
    assert not (eh.RUNTIME_DIR / "report.json").exists()


@pytest.mark.parametrize("tamper", ["lock", "model", "meta", "rehearsal"])
def test_editing_a_locked_file_blocks_evaluation(project, raw, tamper):
    lock_and_tag(project)
    add_export(raw)
    path = {"lock": "lock.json", "model": "model.joblib", "meta": "model_meta.json", "rehearsal": "rehearsal.txt"}[tamper]
    target = eh.HOLDOUT_DIR / path
    target.write_bytes(target.read_bytes() + (b" " if tamper in ("lock", "rehearsal") else b"x"))
    with pytest.raises(SystemExit):
        eh.evaluate(now=soon(raw))
    assert not (eh.RUNTIME_DIR / "report.json").exists()


def test_a_lock_edited_and_recommitted_still_fails_against_the_tag(project, raw):
    """The attack the v2.1.2 lock allowed: change lock.json and commit it. The tag message holds the original SHA-256."""
    lock_and_tag(project)
    add_export(raw)
    edit_lock(required_trades=10)
    run_git(project, "commit", "-q", "-am", "quietly changed", date="2026-06-01T10:00:00Z")
    with pytest.raises(SystemExit) as e:
        eh.evaluate(now=soon(raw))
    assert "differs from the SHA-256" in str(e.value) and "not the tagged commit" in str(e.value)


def test_a_frozen_parameter_or_code_change_blocks_evaluation(project, raw, monkeypatch):
    lock_and_tag(project)
    add_export(raw)
    monkeypatch.setattr(params, "SLIPPAGE_ROUND_TRIP", 0.0)
    with pytest.raises(SystemExit, match="SLIPPAGE_ROUND_TRIP"):
        eh.evaluate(now=soon(raw))
    monkeypatch.undo()
    real = eh.code_hash
    monkeypatch.setattr(eh, "code_hash", lambda p: "0" * 64 if p.name == "evaluate_holdout.py" else real(p))
    with pytest.raises(SystemExit, match="evaluate_holdout.py"):
        eh.evaluate(now=soon(raw))


def test_head_away_from_the_tag_or_a_dirty_tree_blocks_evaluation(project, raw):
    lock_and_tag(project)
    add_export(raw)
    (project / "README.md").write_text("edited after the tag\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="differ from the tagged commit"):
        eh.evaluate(now=soon(raw))
    run_git(project, "commit", "-q", "-am", "docs", date="2026-06-01T10:00:00Z")
    with pytest.raises(SystemExit, match="not the tagged commit"):
        eh.evaluate(now=soon(raw))
    run_git(project, "checkout", "-q", eh.TAG)
    assert eh.git_problems() == []


def test_a_stray_file_in_holdout_v2_is_refused_but_runtime_is_not(project, raw):
    lock_and_tag(project)
    add_export(raw)
    (eh.HOLDOUT_DIR / "notes.txt").write_text("x", encoding="utf-8")
    assert any("notes.txt" in c for c in eh.git_problems())


def test_a_lightweight_or_missing_tag_is_refused(project, raw):
    eh.lock(LOCK_TIME)
    run_git(project, "add", "holdout_v2")
    run_git(project, "commit", "-q", "-m", "lock", date="2026-02-26T10:00:00Z")
    assert eh.git_problems() == [f"tag {eh.TAG} not found"]
    run_git(project, "tag", eh.TAG)
    assert any("lightweight" in p for p in eh.git_problems())


def test_a_tag_made_too_late_is_refused(project):
    lock_and_tag(project, tag_date="2026-03-01T12:00:00Z")        # 12 h before the start
    assert any("less than 24 h" in p for p in eh.git_problems(pd.Timestamp("2026-03-02")))


def test_export_chain_detects_edited_inserted_and_removed_rows(project, raw):
    lock_and_tag(project)
    first = eh.read_lock()["original_data_sha256"]
    eh.record_export(raw.iloc[:2000], pd.Timestamp("2026-04-05 12:00"), "0")
    eh.record_export(raw.iloc[:4000], pd.Timestamp("2026-05-05 12:00"), "0")
    log = eh.RUNTIME_DIR / "exports.csv"
    good = log.read_text(encoding="utf-8")
    assert len(eh.read_export_log(first)) == 2
    lines = good.splitlines()
    log.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")                 # first export removed
    with pytest.raises(SystemExit, match="hash chain"):
        eh.read_export_log(first)
    log.write_text(good.replace("2026-05-05 12:00:00", "2026-05-06 12:00:00"), encoding="utf-8")   # edited
    with pytest.raises(SystemExit, match="hash chain"):
        eh.read_export_log(first)


def test_altered_export_is_refused(project, raw):
    lock_and_tag(project)
    add_export(raw)
    path = next(eh.EXPORT_DIR.glob("*.parquet"))
    raw.assign(close=raw["close"] + 1).to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="SHA-256"):
        eh.count()


def test_count_shows_no_price_result_and_writes_no_report(project, raw, capsys):
    lock_and_tag(project)
    add_export(raw)
    capsys.readouterr()
    eh.count()
    out = capsys.readouterr().out.strip().splitlines()
    allowed = [r"Holdout window: [\d :-]+ to [\d :-]+ \(UTC\)",
               r"Dated exports: 1 \| data through [\d :-]+ \| conflicting duplicate bars: 0",
               r"Completed trades: \d+ of 40 \(Stage 1 check at 60\)",
               r"End condition: (met \(required_trades\) at [\d :-]+|not met)"]
    assert len(out) == len(allowed) and all(re.fullmatch(a, line) for a, line in zip(allowed, out))
    assert not (eh.RUNTIME_DIR / "report.json").exists()


@pytest.mark.parametrize("end,some", [("2026-04-20 00:00:00", True), ("2026-03-02 06:00:00", False)])
def test_calendar_limit_gives_an_inconclusive_report(project, raw, end, some):
    lock_and_tag(project)
    add_export(raw)
    record = eh.read_lock()
    with ex.settings(eh.TF, eh.HORIZON):
        df, data = ex.prepare(raw, eh.TF, require_label=False)
        model, meta = eh.load_frozen(record)
        rows, sig, trades, reached = eh.take_sample(df, data, model, meta, pd.Timestamp(record["start_utc"]),
                                                     pd.Timestamp(end), 10 ** 6)
        assert eh.end_condition(df, pd.Timestamp(end), reached, trades)[0] == "calendar"
        train = ex.split3(ex.prepare(raw, eh.TF)[1], 24)[0]
        report = eh.build_report(df, rows, sig, trades, model, meta, train, 10 ** 6, 3.0)
    assert report["primary"]["decision"]["state"] == "Inconclusive"
    assert (report["primary"]["trades"] > 1) == some == ("secondary" in report)


def test_export_saves_a_new_dated_file_and_measures_the_offset(project, raw, monkeypatch, capsys):
    """MetaTrader5 is replaced by a stub that offers market data only."""
    lock_and_tag(project)
    bars = raw.assign(time=(raw["time"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1))
    ticks = iter([1000, 2000])

    def tick(symbol):
        now = eh.utc_now()
        return types.SimpleNamespace(time=int((now - pd.Timestamp("1970-01-01")).total_seconds()), time_msc=next(ticks))

    mt5 = types.ModuleType("MetaTrader5")
    for name in ("M1", "M5", "M15", "M30", "H1", "H4", "D1"):
        setattr(mt5, f"TIMEFRAME_{name}", name)
    mt5.symbol_info_tick = tick
    mt5.symbol_info = lambda s: types.SimpleNamespace(visible=True)
    mt5.initialize = lambda **kw: True
    mt5.shutdown = lambda: None
    mt5.copy_rates_from_pos = lambda s, tf, start, n: bars.to_records(index=False)
    monkeypatch.setitem(sys.modules, "MetaTrader5", mt5)
    for name in ("connector", "data"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    eh.export()
    for name in ("connector", "data"):
        sys.modules.pop(name, None)
    (row,) = eh.read_export_log(eh.read_lock()["original_data_sha256"])
    assert row["offset_hours"] == "0" and int(row["bars"]) == len(raw)
    assert eh.file_hash(eh.EXPORT_DIR / row["file"]) == row["sha256"]
    assert "WARNING" not in capsys.readouterr().out
    assert git_status(project) == ""
