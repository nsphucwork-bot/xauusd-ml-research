"""bot.handle_signal writes every outcome to the Stage 1 execution log (MetaTrader5 replaced by a stub)."""
import sys
import types
from datetime import datetime, timezone

import pandas as pd
import pytest

import execution_log


@pytest.fixture
def bot(monkeypatch, tmp_path):
    mt5 = types.ModuleType("MetaTrader5")
    for name in ("M1", "M5", "M15", "M30", "H1", "H4", "D1"):
        setattr(mt5, f"TIMEFRAME_{name}", name)
    monkeypatch.setitem(sys.modules, "MetaTrader5", mt5)
    for name in ("bot", "executor", "connector", "data", "live", "risk", "live_price"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import bot as module
    monkeypatch.setattr(module, "TRADE_LOG", tmp_path / "trades.csv")
    monkeypatch.setattr(module, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(module.config, "LOG_DIR", tmp_path)
    monkeypatch.setattr(execution_log, "EXEC_LOG", tmp_path / "exec_log.csv")
    yield module
    for name in ("bot", "executor", "connector", "data", "live", "risk", "live_price"):
        sys.modules.pop(name, None)


def signal_for(bot, seconds_after_close):
    close = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)).floor("s") - pd.Timedelta(seconds=seconds_after_close)
    start = close - pd.Timedelta(minutes=bot.STEP_MIN[bot.config.TIMEFRAME])
    return {"signal": 1, "bar_time_utc": str(start), "atr": 5.0}


def test_an_opened_order_is_logged_with_prices_and_latency(bot, monkeypatch):
    monkeypatch.setattr(bot.risk, "check_new_entry", lambda sym: (True, ""))
    monkeypatch.setattr(bot.executor, "find_entries_for_bar", lambda *a: [])
    monkeypatch.setattr(bot.executor, "open_position", lambda *a, **k: dict(
        ok=True, retcode=10009, comment="ok", price=4000.30, sl=3990.0, tp=4010.0, volume=0.01, ticket=7,
        latency_ms=85.0, requested_price=4000.25, bid=4000.0, ask=4000.25))
    bot.handle_signal(signal_for(bot, 5), True, {})
    (row,) = execution_log.read()
    assert row["event"] == "OPEN" and row["fill_price"] == "4000.3" and row["requested_price"] == "4000.25"
    assert row["bid"] == "4000.0" and row["ask"] == "4000.25" and row["latency_ms"] == "85.0" and row["ticket"] == "7"
    out = execution_log.summarize([row], first=60)
    assert out["adverse_slippage"]["max"] == pytest.approx(0.05) and out["spread_at_decision"]["median"] == pytest.approx(0.25)


def test_a_stale_signal_and_a_failed_order_are_logged(bot, monkeypatch):
    bot.handle_signal(signal_for(bot, 10_000), True, {})
    monkeypatch.setattr(bot.risk, "check_new_entry", lambda sym: (True, ""))
    monkeypatch.setattr(bot.executor, "find_entries_for_bar", lambda *a: [])
    monkeypatch.setattr(bot.executor, "open_position", lambda *a, **k: dict(
        ok=False, retcode=10016, comment="order_send: invalid stops", requested_price=4000.25, bid=4000.0, ask=4000.25,
        latency_ms=40.0))
    bot.handle_signal(signal_for(bot, 5), True, {})
    skip, fail = execution_log.read()
    assert skip["event"] == "SKIP" and "stale" in skip["skip_reason"]
    assert fail["event"] == "FAIL" and fail["retcode"] == "10016" and fail["requested_price"] == "4000.25"
