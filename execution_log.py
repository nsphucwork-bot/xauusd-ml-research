"""Demo execution log for Stage 1 of the holdout: what was requested, what was filled, at what spread and delay.

The file lives in holdout_v2/runtime/, which Git ignores, so appending to it never moves HEAD away from the tag.
It stores no profit or loss. Prices are USD/oz and times are UTC.
"""
import csv
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config

EXEC_LOG = config.BASE_DIR / "holdout_v2" / "runtime" / "exec_log.csv"
COLS = ["time_utc", "bar_time_utc", "signal", "event", "skip_reason", "requested_price", "bid", "ask",
        "fill_price", "latency_ms", "retcode", "comment", "ticket"]
STAGE1_TRADES = 60


def append(row: dict, path: Path = None) -> None:
    """Append one event; unknown keys are ignored and missing ones are left empty."""
    path = EXEC_LOG if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    row = {**row, "time_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore", lineterminator="\n")
        if new_file:
            w.writeheader()
        w.writerow(row)


def read(path: Path = None) -> list:
    path = EXEC_LOG if path is None else Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def adverse_slippage(signal: int, requested: float, fill: float) -> float:
    """Return the fill price minus the requested price, signed so that a worse fill is positive (USD/oz)."""
    return (fill - requested) if signal == 1 else (requested - fill)


def _quantiles(x) -> dict:
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
            "p90": float(np.percentile(x, 90)), "max": float(x.max())}


def summarize(rows: list, first: int = STAGE1_TRADES, assumed_spread: float = None,
              assumed_slippage: float = 0.05, max_spread: float = None) -> dict:
    """Describe the first `first` opened positions and every skip and failure; no profit or loss.

    assumed_spread: median per-bar spread of the research data; assumed_slippage: the backtest charge per trade.
    """
    opened = [r for r in rows if r["event"] == "OPEN"][:first]
    spread = [float(r["ask"]) - float(r["bid"]) for r in opened if r["ask"] and r["bid"]]
    slip = [adverse_slippage(int(r["signal"]), float(r["requested_price"]), float(r["fill_price"]))
            for r in opened if r["requested_price"] and r["fill_price"]]
    latency = [float(r["latency_ms"]) for r in opened if r["latency_ms"]]
    skips, fails = {}, {}
    for r in rows:
        if r["event"] == "SKIP":
            skips[r["skip_reason"]] = skips.get(r["skip_reason"], 0) + 1
        elif r["event"] == "FAIL":
            key = f"{r['retcode']} {r['comment']}".strip()
            fails[key] = fails.get(key, 0) + 1
    out = {"opened_counted": len(opened), "stage1_target": first, "complete": len(opened) >= first,
           "spread_at_decision": _quantiles(spread), "adverse_slippage": _quantiles(slip),
           "latency_ms": _quantiles(latency), "skipped": skips, "failed": fails,
           "assumed_spread_median": assumed_spread, "assumed_slippage": assumed_slippage}
    if slip:
        out["share_slippage_above_assumed"] = float(np.mean(np.asarray(slip) > assumed_slippage))
    if spread and assumed_spread is not None:
        out["share_spread_above_assumed_x2"] = float(np.mean(np.asarray(spread) > 2 * assumed_spread))
    if spread and max_spread is not None:
        out["share_spread_above_max"] = float(np.mean(np.asarray(spread) > max_spread))
    return out
