"""The holdout evaluator on synthetic data: window, sample, decision rules, lock and the count-only mode."""
import json
import math
import re
import sys
import time
import types

import joblib
import numpy as np
import pandas as pd
import pytest

import evaluate_holdout as eh
import experiments as ex
import signals
from features import FEATURE_COLS
from test_parity import Dummy, synthetic_m5

START = pd.Timestamp("2026-03-02")           # a Monday inside the synthetic sample
META = {"timeframe": "H1", "thr": 0.45, "rmin": 0.0}


@pytest.fixture(scope="module")
def raw():
    return synthetic_m5(12 * 24 * 150)


def sample(raw, start=START, end=None, required=10 ** 9):
    with ex.settings("H1", 24):
        df, data = ex.prepare(raw, "H1")
        return df, data, eh.take_sample(df, data, Dummy(), META, start, end, required)


@pytest.mark.parametrize("now,start", [("2026-12-04 15:00", "2026-12-07"), ("2026-12-06 23:59", "2026-12-07"),
                                       ("2026-12-07 00:00", "2026-12-14"), ("2026-12-07 08:00", "2026-12-14")])
def test_holdout_starts_on_the_next_monday(now, start):
    assert eh.next_monday(pd.Timestamp(now)) == pd.Timestamp(start)


@pytest.mark.parametrize("args,claims", [
    ((554, 554, 0.5, 6.0, 0.01, 4.0, 3.0), ["net edge on the holdout", "timing skill"]),
    ((554, 554, 0.5, 6.0, 0.01, 4.0, 4.5), ["net edge on the holdout"]),
    ((554, 554, 0.2, 2.5, 0.01, 1.4, 2.0),
     ["net edge on the holdout", "an effect of 3 USD/oz or larger is not supported"]),
    ((554, 554, -2.0, 2.9, 0.40, 0.5, 2.0), ["an effect of 3 USD/oz or larger is not supported"]),
    ((554, 554, 0.5, 6.0, 0.05, 4.0, 3.0), ["inconclusive"]),
    ((554, 554, -1.0, 5.0, 0.01, 4.0, 3.0), ["inconclusive"]),
    ((553, 554, 1.0, 2.0, 0.001, 1.5, 1.0), ["inconclusive"]),
])
def test_decision_rules(args, claims):
    assert eh.decide(*args, delta=3.0) == claims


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
        again = ex.run_backtest(df, ex.frame(rows, sig), ex.DYNAMIC_COST)
    pd.testing.assert_frame_equal(again, trades)


def test_calendar_end_excludes_windows_that_cross_it(raw):
    end = pd.Timestamp("2026-04-20")
    df, _, (rows, _, trades, reached) = sample(raw, end=end)
    index = pd.Index(df["time"])
    last = index.get_indexer(rows["time"]) + 24
    assert not reached and len(trades) and df["time"].iloc[last].max() < end and trades["exit_time"].max() < end
    assert eh.end_condition(df, end, False) == "calendar"
    assert eh.end_condition(df, df["time"].iloc[-1] + pd.Timedelta(hours=1), False) is None


def test_regimes_use_only_completed_days():
    times = pd.date_range("2026-01-05", "2026-03-31 23:00", freq="1h")
    close = np.full(len(times), 100.0)
    close[times >= "2026-03-02"] = 110.0
    df = pd.DataFrame({"time": times, "close": close})
    got = eh.regimes(df, pd.Series(pd.to_datetime(["2026-01-12 10:00", "2026-03-02 10:00", "2026-03-03 10:00"])))
    assert list(got) == ["unknown", "sideways", "rising"]


# ---------------------------------------------------------------- full workflow in a temporary directory

@pytest.fixture
def project(tmp_path, monkeypatch, raw):
    data = tmp_path / "data"
    models = tmp_path / "models"
    data.mkdir(), models.mkdir()
    monkeypatch.setattr(eh, "HOLDOUT_DIR", tmp_path / "holdout")
    monkeypatch.setattr(eh, "EXPORT_DIR", data / "holdout")
    monkeypatch.setattr(eh, "ORIGINAL", data / "XAUUSDm_M5.parquet")
    monkeypatch.setattr(signals, "MODEL_DIR", models)
    original = raw[raw["time"] < "2026-02-27"]
    original.to_parquet(eh.ORIGINAL, index=False)
    k = math.sqrt(2)
    meta = {"symbol": "XAUUSDm", "model": "LogReg", "timeframe": "H1", "horizon_bars": 24, "thr": 0.40, "rmin": 0.0,
            "atr_k": k, "sl_atr": k, "tp_atr": k, "features": FEATURE_COLS, "matches_results": True,
            "selected_on_validation": True, "data_sha256": eh.file_hash(eh.ORIGINAL)}
    (models / signals.BOT_META).write_text(json.dumps(meta), encoding="utf-8")
    joblib.dump(Dummy(), models / signals.BOT_MODEL)
    return tmp_path


def edit_lock(**values):
    path = eh.HOLDOUT_DIR / "lock.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(values)
    path.write_text(json.dumps(record), encoding="utf-8")


def add_export(raw):
    eh.record_export(raw, pd.Timestamp("2026-06-05 12:00"), "0")


def test_lock_is_written_once_and_rejects_another_model(project):
    record = eh.lock(pd.Timestamp("2026-02-27 12:00"))
    assert record["start_utc"] == "2026-03-02 00:00:00" and record["end_utc"] == "2028-03-02 00:00:00"
    assert record["required_trades"] == 554 and record["delta"] == 3.0
    assert eh.changes_since_lock(eh.read_lock()) == []
    with pytest.raises(SystemExit, match="never overwritten"):
        eh.lock()
    (eh.HOLDOUT_DIR / "lock.json").unlink()
    meta_path = signals.MODEL_DIR / signals.BOT_META
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps({**meta, "model": "LightGBM"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="model"):
        eh.lock()


def test_altered_model_or_export_is_refused(project, raw):
    eh.lock(pd.Timestamp("2026-02-27 12:00"))
    add_export(raw)
    path = next(eh.EXPORT_DIR.glob("*.parquet"))
    raw.assign(close=raw["close"] + 1).to_parquet(path, index=False)
    with pytest.raises(SystemExit, match="SHA-256"):
        eh.count()
    (eh.HOLDOUT_DIR / "model.joblib").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="lock.json"):
        eh.count()


def test_count_shows_no_price_result_and_writes_nothing(project, raw, capsys):
    eh.lock(pd.Timestamp("2026-02-27 12:00"))
    add_export(raw)
    before = {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}
    capsys.readouterr()
    eh.count()
    out = capsys.readouterr().out.strip().splitlines()
    allowed = [r"Holdout window: [\d :-]+ to [\d :-]+ \(UTC\)",
               r"Dated exports: 1 \| data through [\d :-]+ \| conflicting duplicate bars: 0",
               r"Completed trades: \d+ of 554",
               r"End condition: not met"]
    assert len(out) == len(allowed) and all(re.fullmatch(a, line) for a, line in zip(allowed, out))
    assert {p: p.read_bytes() for p in project.rglob("*") if p.is_file()} == before


def test_evaluate_refuses_before_the_end_condition(project, raw, capsys):
    eh.lock(pd.Timestamp("2026-02-27 12:00"))
    add_export(raw)
    with pytest.raises(SystemExit, match="End condition not met"):
        eh.evaluate()
    assert not (eh.HOLDOUT_DIR / "report.json").exists() and not (eh.HOLDOUT_DIR / "trades.csv").exists()


def test_evaluate_reports_the_first_required_trades(project, raw):
    eh.lock(pd.Timestamp("2026-02-27 12:00"))
    add_export(raw)
    edit_lock(required_trades=40)
    eh.evaluate()
    report = json.loads((eh.HOLDOUT_DIR / "report.json").read_text(encoding="utf-8"))
    trades = pd.read_csv(eh.HOLDOUT_DIR / "trades.csv", parse_dates=["entry_time", "exit_time"])
    p, s = report["primary"], report["secondary"]
    assert report["end_condition"] == "required_trades" and p["trades"] == 40 == len(trades)
    assert np.isclose(p["net_per_trade"], trades["pnl"].mean()) and p["net_ci_lo"] <= p["net_per_trade"] <= p["net_ci_hi"]
    assert trades["entry_time"].min() > pd.Timestamp("2026-03-02")
    assert p["claims"] and 0 < p["perm_p"] <= 1 and 0 < p["count_perm_p"] <= 1
    assert sum(r["trades"] for r in s["regimes"]) == 40 == sum(r["trades"] for r in s["sessions"])
    assert [r["group"] for r in s["regimes"]][:3] == ["rising", "falling", "sideways"]
    assert all(r["status"] == "untested" for r in s["regimes"])
    assert all(r["trades"] == r["long_trades"] + r["short_trades"] for r in s["regimes"])
    assert sum(r["always_long_trades"] for r in s["regimes"]) == s["always_long"]["trades"]
    assert s["signals_skipped_for_gaps"] == 0 and set(s["auc"]) == {"LogReg", "HourLookup"}


def test_changed_settings_block_evaluation(project, raw):
    eh.lock(pd.Timestamp("2026-02-27 12:00"))
    add_export(raw)
    edit_lock(required_trades=40, params={**eh.read_lock()["params"], "SLIPPAGE_ROUND_TRIP": 0.0})
    with pytest.raises(SystemExit, match="SLIPPAGE_ROUND_TRIP"):
        eh.evaluate()
    eh.evaluate(acknowledge_changes=True)
    report = json.loads((eh.HOLDOUT_DIR / "report.json").read_text(encoding="utf-8"))
    assert report["changed_since_lock"] == ["params: SLIPPAGE_ROUND_TRIP"]


def test_signals_on_gap_windows_are_counted(raw):
    holed = raw[(raw["time"] < "2026-03-11 02:00") | (raw["time"] >= "2026-03-11 09:00")]
    with ex.settings("H1", 24):
        df, _ = ex.prepare(holed, "H1")
        assert df["gap_before"].sum() == 1
        everything = eh.gap_skipped(df, Dummy(), META, START, None, None)
        assert 0 < everything <= 24
        assert eh.gap_skipped(df, Dummy(), META, pd.Timestamp("2026-04-01"), None, None) == 0


def test_export_saves_a_new_dated_file_and_measures_the_offset(project, raw, monkeypatch, capsys):
    """MetaTrader5 is replaced by a stub that offers market data only."""
    eh.lock(pd.Timestamp("2026-02-27 12:00"))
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
    (row,) = eh.read_export_log()
    assert row["offset_hours"] == "0" and int(row["bars"]) == len(raw)
    assert eh.file_hash(eh.EXPORT_DIR / row["file"]) == row["sha256"]
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.parametrize("end,some", [("2026-04-20 00:00:00", True), ("2026-03-02 06:00:00", False)])
def test_calendar_limit_gives_an_inconclusive_report(project, raw, end, some):
    eh.lock(pd.Timestamp("2026-02-27 12:00"))
    add_export(raw)
    edit_lock(end_utc=end)
    eh.evaluate()
    report = json.loads((eh.HOLDOUT_DIR / "report.json").read_text(encoding="utf-8"))
    assert report["end_condition"] == "calendar" and report["primary"]["claims"] == ["inconclusive"]
    assert (report["primary"]["trades"] > 1) == some == ("secondary" in report)
