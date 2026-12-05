"""Stage 1 execution log: appends rows, summarises spread, slippage and delay, holds no profit or loss."""
import numpy as np
import pytest

import execution_log as log


def opened(signal, requested, fill, bid, ask, latency):
    return {"event": "OPEN", "signal": signal, "requested_price": requested, "fill_price": fill, "bid": bid, "ask": ask,
            "latency_ms": latency, "skip_reason": "", "retcode": 10009, "comment": "ok"}


def test_slippage_is_positive_when_the_fill_is_worse():
    assert log.adverse_slippage(1, 100.0, 100.07) == pytest.approx(0.07)       # bought higher than asked
    assert log.adverse_slippage(-1, 100.0, 99.93) == pytest.approx(0.07)       # sold lower than asked
    assert log.adverse_slippage(1, 100.0, 99.98) == pytest.approx(-0.02)       # price improvement


def test_summary_counts_the_first_sixty_and_every_skip_and_failure():
    rows = [opened(1, 100.0, 100.0 + 0.01 * i, 99.8, 100.0, 120 + i) for i in range(70)]
    rows += [{"event": "SKIP", "skip_reason": "stale signal", "signal": 1} for _ in range(3)]
    rows += [{"event": "FAIL", "retcode": 10016, "comment": "invalid stops", "signal": -1}]
    out = log.summarize(rows, first=60, assumed_spread=0.25, assumed_slippage=0.05, max_spread=0.60)
    assert out["opened_counted"] == 60 and out["complete"] is True
    assert out["adverse_slippage"]["n"] == 60 and out["adverse_slippage"]["max"] == pytest.approx(0.59)
    assert out["spread_at_decision"]["median"] == pytest.approx(0.2)
    assert out["share_slippage_above_assumed"] == pytest.approx(np.mean([0.01 * i > 0.05 for i in range(60)]))
    assert out["skipped"] == {"stale signal": 3} and out["failed"] == {"10016 invalid stops": 1}
    assert not any("pnl" in k or "profit" in k for k in out)


def test_summary_of_an_empty_log_is_incomplete_not_an_error():
    out = log.summarize([])
    assert out["opened_counted"] == 0 and out["complete"] is False and out["adverse_slippage"] == {"n": 0}


def test_append_writes_a_header_once_and_ignores_unknown_keys(tmp_path):
    path = tmp_path / "runtime" / "exec_log.csv"
    log.append({"event": "SKIP", "skip_reason": "x", "unknown": 1}, path)
    log.append({"event": "OPEN", "signal": 1, "bid": 1.0, "ask": 1.2}, path)
    rows = log.read(path)
    assert len(rows) == 2 and rows[0]["skip_reason"] == "x" and rows[1]["ask"] == "1.2"
    assert path.read_text(encoding="utf-8").count("time_utc,bar_time_utc") == 1
