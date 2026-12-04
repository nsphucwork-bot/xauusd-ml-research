"""Compare results/ with the snapshot in results_golden/: every numeric value must be identical.

Usage: python verify_golden.py (labels and column names may differ, numbers may not).
"""
import json
import sys

import numpy as np
import pandas as pd

import config

NEW, OLD = config.BASE_DIR / "results", config.BASE_DIR / "results_golden"
JSON_RENAMES = {"slippage": "slippage_round_trip"}


def numeric_equal(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    """True if shapes match and numeric columns are equal position by position."""
    if old.shape != new.shape:
        return False
    a, b = old.select_dtypes("number"), new.select_dtypes("number")
    return a.shape == b.shape and np.array_equal(a.to_numpy(float), b.to_numpy(float), equal_nan=True)


def main() -> int:
    """Print one line per file and return the number of mismatches."""
    bad = 0
    for path in sorted(OLD.glob("*.csv")):
        ok = numeric_equal(pd.read_csv(path), pd.read_csv(NEW / path.name))
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {path.name}")
    for name in ("chosen.json", "protocol.json"):
        old, new = (json.loads((d / name).read_text(encoding="utf-8")) for d in (OLD, NEW))
        old = {JSON_RENAMES.get(k, k): v for k, v in old.items()}
        shared = [k for k, v in old.items() if k in new and not isinstance(v, str) and k != "changes_vs_v1"]
        diff = [k for k in shared if old[k] != new[k]]
        bad += bool(diff)
        print(f"{'FAIL' if diff else 'OK  '} {name} ({len(shared)} shared non-text keys) {diff or ''}")
    print(f"{bad} mismatching file(s)")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
