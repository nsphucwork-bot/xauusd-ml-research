"""Evaluate the frozen H1/24 LogReg configuration on the pre-specified holdout (HOLDOUT_PROTOCOL_v2.md).

Usage:
  python evaluate_holdout.py rehearse            # examined test window; must reproduce the committed audit; writes holdout_v2/rehearsal.txt
  python evaluate_holdout.py rehearse --compare  # same run on another computer; compares with the committed rehearsal.txt, writes nothing
  python evaluate_holdout.py lock                # once, after the rehearsal; writes holdout_v2/ and the tag message
  python evaluate_holdout.py export              # Windows + MT5: save a new dated raw export (reads market data only)
  python evaluate_holdout.py count               # number of completed trades; shows and stores no price result
  python evaluate_holdout.py stage1              # spread, slippage and delay of the first 60 Demo orders; no profit or loss
  python evaluate_holdout.py evaluate            # refuses until the end condition is met; writes the report once

There is no option that overrides a failed check. All values are USD per ounce.
"""
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
import directional_decomposition as dd
import execution_log
import experiments as ex
import params
import signals
from features import FEATURE_COLS, build_features
from signals import predict_probs

TF, HORIZON, MODEL, THR, RMIN = "H1", 24, "LogReg", 0.40, 0.0
ENGINE = {"causal": True, "lookback": 0}   # v2.2 gap rule: no signal is dropped for a break after its bar
DELTA = 3.0                     # smallest net effect of interest per trade
REQUIRED_TRADES = 720           # 80% power for DELTA, see HOLDOUT_PROTOCOL_v2.md section 6
STAGE1_TRADES = 60
CALENDAR_MONTHS = 24
MIN_START_HOURS = 48            # the start is the first Monday at least this long after the lock; the tag must precede it by 24 h
TAG_MARGIN_HOURS = 24
EVAL_WINDOW_DAYS = 30           # evaluate within this many days after the end condition
TAG = "v2.2.0"
BLOCK, N_BOOT, N_PERM, AUC_BOOT = 5, 5000, 1000, 500
AUC_BLOCK = max(48, 4 * HORIZON)
REGIME_DAYS, REGIME_CUT, REGIME_MIN_TRADES, REGIME_DOMINANCE = 20, 0.03, 100, 0.80
PUBLIC_MODEL_SHA256 = "7b3f4815a1b5ebd86bb236e1d2f2f037cc642bf32caf10b9c02179aeb17a2de8"   # holdout/model.joblib, public since tag v2.1.2

ROOT = config.BASE_DIR
HOLDOUT_DIR = ROOT / "holdout_v2"                 # tracked: model, meta, rehearsal.txt, lock.json
RUNTIME_DIR = HOLDOUT_DIR / "runtime"             # ignored by Git: exports, logs, report; never moves HEAD from the tag
EXPORT_DIR = RUNTIME_DIR / "exports"
SOURCE_DIR = ROOT / "holdout"                     # the v2.1.2 bundle; its model is reused (hash fixed above)
ORIGINAL = config.DATA_DIR / f"{config.SYMBOL}_M5.parquet"
EXPORT_COLS = ["file", "sha256", "exported_utc", "first_bar", "last_bar", "bars", "offset_hours", "chain"]
CODE_FILES = ["backtest.py", "clean.py", "directional_decomposition.py", "evaluate_holdout.py", "experiments.py",
              "features.py", "gap_guard.py", "labels.py", "signals.py"]
FROZEN_PARAMS = ["SERVER_UTC_OFFSET_HOURS", "TRAIN_FRAC", "VAL_FRAC", "SLIPPAGE_ROUND_TRIP",
                 "SLIPPAGE_SENSITIVITY", "GAP_MIN_HOURS", "POINT", "SPREAD_FLOOR_POINTS", "SEEDS"]
FROZEN_PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib"]
TAG_LINE = re.compile(r"^lock\.json sha256: ([0-9a-f]{64})$", re.M)


# ---------------------------------------------------------------- files and lock

def file_hash(path: Path) -> str:
    """Return the SHA-256 of the file bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash(path: Path) -> str:
    """Return the SHA-256 of a source file with line endings normalised (Git on Windows may use CRLF)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def start_after(now: pd.Timestamp) -> pd.Timestamp:
    """Return 00:00 UTC of the first Monday at least MIN_START_HOURS after now (naive UTC)."""
    day = (now + pd.Timedelta(hours=MIN_START_HOURS)).ceil("D")
    return day + pd.Timedelta(days=(7 - day.day_of_week) % 7)


def utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)).floor("s")


def current_settings() -> dict:
    """Return code hashes, frozen parameters, engine settings and package versions of this checkout."""
    base = Path(__file__).parent
    return {"code_sha256": {f: code_hash(base / f) for f in CODE_FILES},
            "params": json.loads(json.dumps({k: getattr(params, k) for k in FROZEN_PARAMS})),
            "engine": dict(ENGINE),
            "packages": {p: version(p) for p in FROZEN_PACKAGES}}


def settings_digest() -> str:
    return hashlib.sha256(json.dumps(current_settings(), sort_keys=True).encode()).hexdigest()


def changes_since_lock(lock: dict) -> list:
    """Return a description of every frozen item that differs from the lock."""
    now, out = current_settings(), []
    for group, values in now.items():
        for key, value in values.items():
            if lock.get(group, {}).get(key) != value:
                out.append(f"{group}: {key}")
    return out


def check_meta(meta: dict) -> None:
    """Refuse to use a bundle that is not the pre-specified configuration."""
    k = math.sqrt(HORIZON / 12)
    expected = {"symbol": config.SYMBOL, "model": MODEL, "timeframe": TF, "horizon_bars": HORIZON,
                "thr": THR, "rmin": RMIN, "features": FEATURE_COLS,
                "matches_results": True, "selected_on_validation": True}
    wrong = [key for key, value in expected.items() if meta.get(key) != value]
    wrong += [key for key in ("atr_k", "sl_atr", "tp_atr") if not np.isclose(meta.get(key, np.nan), k)]
    if wrong:
        raise SystemExit(f"The bundle is not the frozen configuration; differs in: {', '.join(wrong)}")


def read_lock() -> dict:
    path = HOLDOUT_DIR / "lock.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run python evaluate_holdout.py lock first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_frozen(record: dict):
    """Return (model, meta) after verifying their hashes against the lock."""
    model_path, meta_path = HOLDOUT_DIR / "model.joblib", HOLDOUT_DIR / "model_meta.json"
    if file_hash(model_path) != record["model_sha256"] or file_hash(meta_path) != record["meta_sha256"]:
        raise SystemExit("The files in holdout_v2/ do not match the hashes in lock.json.")
    return joblib.load(model_path), json.loads(meta_path.read_text(encoding="utf-8"))


def source_model():
    """Return (model, meta) of the model fixed publicly with tag v2.1.2, after checking its hash."""
    model_path, meta_path = SOURCE_DIR / "model.joblib", SOURCE_DIR / "model_meta.json"
    if not model_path.exists() or file_hash(model_path) != PUBLIC_MODEL_SHA256:
        raise SystemExit(f"{model_path} is missing or is not the model fixed with tag v2.1.2 ({PUBLIC_MODEL_SHA256}).")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    check_meta(meta)
    return joblib.load(model_path), meta


# ---------------------------------------------------------------- Git checks

def git(*args):
    """Return (exit code, stdout) of a git command in the repository root."""
    try:
        p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    except OSError as e:
        return 127, str(e)
    return p.returncode, p.stdout.strip()


def tracked_changes(strangers: bool = True) -> list:
    """Return tracked files that differ from HEAD and, if strangers, untracked files inside holdout_v2/ outside runtime/."""
    rc, out = git("status", "--porcelain", "--untracked-files=no")
    changes = [line for line in out.splitlines() if line.strip()] if rc == 0 else ["git status failed"]
    if strangers:
        rc, out = git("status", "--porcelain", "--untracked-files=all", "--", HOLDOUT_DIR.relative_to(ROOT).as_posix())
        changes += [line for line in out.splitlines() if line.startswith("??")]
    return changes


def git_problems(start: pd.Timestamp = None) -> list:
    """Return every reason why this checkout is not the tagged commit; an empty list means it is."""
    lock_path = HOLDOUT_DIR / "lock.json"
    rel = lock_path.relative_to(ROOT).as_posix()
    rc, kind = git("cat-file", "-t", f"refs/tags/{TAG}")
    if rc != 0:
        return [f"tag {TAG} not found"]
    out = []
    if kind != "tag":
        out.append(f"{TAG} is a lightweight tag; an annotated tag is required")
    else:
        _, message = git("for-each-ref", f"refs/tags/{TAG}", "--format=%(contents)")
        found = TAG_LINE.search(message)
        if not found:
            out.append(f"the message of tag {TAG} has no line 'lock.json sha256: <hash>'")
        elif found.group(1) != file_hash(lock_path):
            out.append(f"lock.json differs from the SHA-256 written in the message of tag {TAG}")
        if start is not None:
            _, stamp = git("for-each-ref", f"refs/tags/{TAG}", "--format=%(taggerdate:unix)")
            if stamp.isdigit():
                tagged = pd.Timestamp(int(stamp), unit="s")
                if tagged > start - pd.Timedelta(hours=TAG_MARGIN_HOURS):
                    out.append(f"the tag is dated {tagged}, less than {TAG_MARGIN_HOURS} h before the start {start}")
    if git("cat-file", "-e", f"refs/tags/{TAG}:{rel}")[0] != 0:
        out.append(f"{rel} is not part of the tagged commit")
    head, tagged_commit = git("rev-parse", "HEAD")[1], git("rev-parse", f"refs/tags/{TAG}^{{commit}}")[1]
    if head != tagged_commit:
        out.append(f"HEAD ({head[:7]}) is not the tagged commit ({tagged_commit[:7]}); run: git checkout {TAG}")
    changes = tracked_changes()
    if changes:
        out.append("files differ from the tagged commit: " + "; ".join(changes[:5]))
    return out


# ---------------------------------------------------------------- lock

def rehearsal_ok(path: Path = None) -> bool:
    """True if rehearsal.txt says it passed and was produced by the code and settings of this checkout."""
    path = HOLDOUT_DIR / "rehearsal.txt" if path is None else path
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    return "Rehearsal passed" in text and f"Code digest: {settings_digest()}" in text.splitlines()


def lock(now: pd.Timestamp = None, check_git: bool = True) -> dict:
    """Write holdout_v2/ (model, meta, lock.json) after a passed rehearsal on the committed code; once only."""
    path = HOLDOUT_DIR / "lock.json"
    if path.exists():
        raise SystemExit(f"{path} already exists. A lock is never overwritten.")
    if not rehearsal_ok():
        raise SystemExit("holdout_v2/rehearsal.txt is missing, failed, or was made with different code. "
                         "Run python evaluate_holdout.py rehearse and finish it before the lock.")
    if check_git and (changes := tracked_changes(strangers=False)):
        raise SystemExit("Commit the code first; tracked files differ from HEAD: " + "; ".join(changes[:5]))
    model, meta = source_model()
    now = utc_now() if now is None else now
    start = start_after(now)
    if file_hash(ORIGINAL) != meta["data_sha256"]:
        raise SystemExit(f"{ORIGINAL} is not the file the bundle was fitted on.")
    shutil.copyfile(SOURCE_DIR / "model.joblib", HOLDOUT_DIR / "model.joblib")
    shutil.copyfile(SOURCE_DIR / "model_meta.json", HOLDOUT_DIR / "model_meta.json")
    record = {"created_utc": str(now), "start_utc": str(start),
              "end_utc": str(start + pd.DateOffset(months=CALENDAR_MONTHS)),
              "delta": DELTA, "required_trades": REQUIRED_TRADES, "stage1_trades": STAGE1_TRADES, "tag": TAG,
              "original_data_sha256": meta["data_sha256"],
              "model_sha256": file_hash(HOLDOUT_DIR / "model.joblib"),
              "meta_sha256": file_hash(HOLDOUT_DIR / "model_meta.json"),
              "rehearsal_sha256": file_hash(HOLDOUT_DIR / "rehearsal.txt"), **current_settings()}
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    (RUNTIME_DIR / "tag_message.txt").write_text(tag_message(record), encoding="utf-8", newline="\n")
    return record


def tag_message(record: dict) -> str:
    return (f"{TAG}: holdout protocol v2 locked\n\nlock.json sha256: {file_hash(HOLDOUT_DIR / 'lock.json')}\n"
            f"start_utc: {record['start_utc']}\nmodel sha256: {record['model_sha256']}\n")


# ---------------------------------------------------------------- data

def chain_value(previous: str, file: str, sha: str, exported: str) -> str:
    return hashlib.sha256("|".join([previous, file, sha, exported]).encode()).hexdigest()


def read_export_log(first: str = "") -> list:
    """Return the recorded exports after checking the hash chain (first: the original data SHA-256)."""
    path = RUNTIME_DIR / "exports.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    previous = first
    for row in rows:
        previous = chain_value(previous, row["file"], row["sha256"], row["exported_utc"])
        if row["chain"] != previous:
            raise SystemExit(f"{path}: the record of {row['file']} does not fit the hash chain (a row was edited, "
                             "inserted or removed).")
    return rows


def merge_exports(frames: list):
    """Merge raw M5 exports in recorded order; return (bars, number of conflicting duplicate bars).

    The last bar of every export is still forming and is dropped. Where two exports contain the same
    bar, the version recorded first is kept.
    """
    both = pd.concat([f.sort_values("time").iloc[:-1] for f in frames], ignore_index=True)
    values = [c for c in ("open", "high", "low", "close", "tick_volume", "spread") if c in both.columns]
    distinct = both.drop_duplicates(["time"] + values)
    conflicts = int(distinct["time"].duplicated().sum())
    merged = both.drop_duplicates("time", keep="first").sort_values("time").reset_index(drop=True)
    return merged, conflicts


def load_data(record: dict):
    """Return (original export, merged bars, conflicts, number of dated exports) after hash checks."""
    if file_hash(ORIGINAL) != record["original_data_sha256"]:
        raise SystemExit(f"{ORIGINAL} differs from the original export. Do not run data.py over it.")
    original = pd.read_parquet(ORIGINAL)
    frames = [original]
    for row in read_export_log(record["original_data_sha256"]):
        path = EXPORT_DIR / row["file"]
        if not path.exists():
            raise SystemExit(f"{path} is listed in exports.csv but missing.")
        if file_hash(path) != row["sha256"]:
            raise SystemExit(f"{path} does not match its recorded SHA-256.")
        frames.append(pd.read_parquet(path))
    merged, conflicts = merge_exports(frames)
    return original, merged, conflicts, len(frames) - 1


# ---------------------------------------------------------------- trades

def run(df, rows, sig, slippage=None, cost=ex.DYNAMIC_COST):
    """Bid/Ask engine with the causal gap rule on the given signal rows."""
    return ex.run_backtest(df, ex.frame(rows, sig), cost, slippage=slippage, **ENGINE)


def window_rows(df: pd.DataFrame, data: pd.DataFrame, start, end) -> pd.DataFrame:
    """Return signal rows from start whose whole holding window opens before end (None: no limit)."""
    rows = data[data["time"] >= start]
    if end is not None and len(rows):
        last = pd.Index(df["time"]).get_indexer(rows["time"]) + params.HORIZON_BARS
        ok = last < len(df)
        ok[ok] = df["time"].to_numpy()[last[ok]] < np.datetime64(end)
        rows = rows[ok]
    return rows.reset_index(drop=True)


def take_sample(df, data, model, meta, start, end, required):
    """Call inside ex.settings(). Return (signal rows, signals, trades, reached).

    The sample is every completed trade in the window, cut after the required number. Rows and signals
    are cut at the signal bar of the last trade in that case.
    """
    rows = window_rows(df, data, start, end)
    if len(rows) == 0:
        return rows, np.zeros(0, int), run(df, rows, np.zeros(0, int)), False
    sig = ex.make_signal(predict_probs(model, rows[FEATURE_COLS]), rows, meta["thr"], meta["rmin"])
    trades = run(df, rows, sig)
    reached = len(trades) >= required
    if reached:
        trades = trades.iloc[:required].reset_index(drop=True)
        entry = pd.Index(df["time"]).get_loc(trades["entry_time"].iloc[-1])
        keep = (rows["time"] <= df["time"].iloc[entry - 1]).to_numpy()
        rows, sig = rows[keep].reset_index(drop=True), sig[keep]
    return rows, sig, trades, reached


def end_condition(df: pd.DataFrame, end, reached: bool, trades: pd.DataFrame = None):
    """Return (status, time it was met): 'required_trades', 'calendar' or (None, None)."""
    if reached:
        index = pd.Index(df["time"])
        step = df["time"].diff().median()
        signal_bar = index.get_loc(trades["entry_time"].iloc[-1]) - 1
        return "required_trades", df["time"].iloc[signal_bar + params.HORIZON_BARS] + step
    if end is not None and len(df) and df["time"].iloc[-1] >= end:
        return "calendar", pd.Timestamp(end)
    return None, None


# ---------------------------------------------------------------- statistics

def decide(n, required, ci_lo, ci_hi, perm_p, observed, null_p95, regime_share=0.0, delta=DELTA) -> dict:
    """Apply the decision rules of the protocol; exactly one state is returned.

    Pass: a positive net edge is shown. Fail: no positive edge is shown and an effect of delta or more is rejected.
    Inconclusive: everything else. The rules are checked in this order, so the states cannot overlap.
    """
    reasons = []
    if n < required:
        return {"state": "Inconclusive", "timing_skill": False, "small_effect": False,
                "reasons": [f"{n} of {required} required trades"]}
    if regime_share > REGIME_DOMINANCE:
        reasons.append(f"one regime holds {regime_share:.0%} of the trades (limit {REGIME_DOMINANCE:.0%})")
    positive = ci_lo > 0 and perm_p < 0.05
    if positive and not reasons:
        return {"state": "Pass", "timing_skill": bool(observed > null_p95), "small_effect": bool(ci_hi < delta),
                "reasons": ["net interval above 0 and net permutation p < 0.05"]}
    if not positive and ci_hi < delta:
        return {"state": "Fail", "timing_skill": False, "small_effect": False,
                "reasons": [f"interval upper bound {ci_hi:.2f} is below delta {delta:g}"] + reasons}
    return {"state": "Inconclusive", "timing_skill": False, "small_effect": False,
            "reasons": reasons or ["the interval contains 0 or delta without a positive net edge"]}


def regimes(df: pd.DataFrame, entry_times) -> np.ndarray:
    """Label each entry by the return over the previous REGIME_DAYS completed weekday closes (UTC)."""
    week = df[df["time"].dt.day_of_week < 5]
    daily = week.groupby(week["time"].dt.floor("D"))["close"].last()
    out = []
    for t in pd.to_datetime(entry_times):
        i = daily.index.searchsorted(t.floor("D"))         # days strictly before the entry day
        if i <= REGIME_DAYS:
            out.append("unknown")
            continue
        r = daily.iloc[i - 1] / daily.iloc[i - 1 - REGIME_DAYS] - 1
        out.append("rising" if r > REGIME_CUT else "falling" if r < -REGIME_CUT else "sideways")
    return np.array(out, dtype=object)


def regime_share(df: pd.DataFrame, trades: pd.DataFrame) -> float:
    """Return the largest share of the trades that falls in one regime (unknown counts in the denominator)."""
    if len(trades) == 0:
        return 0.0
    labels = regimes(df, trades["entry_time"])
    return max((labels == name).sum() for name in ("rising", "falling", "sideways")) / len(trades)


def break_stats(df, rows, sig, trades) -> dict:
    """Describe how breaks affected the sample: signals not filled before a break and trades held across one."""
    times = df["time"].to_numpy()
    step = np.median(np.diff(times))
    pos = pd.Index(df["time"]).get_indexer(rows["time"])
    follows = np.zeros(len(pos), bool)
    ok = pos + 1 < len(df)
    follows[ok] = (times[pos[ok] + 1] - times[pos[ok]]) > step
    gap = df["gap_before"].to_numpy()
    index = pd.Index(df["time"])
    held = sum(bool(gap[a + 1: b + 1].any()) for a, b in
               zip(index.get_indexer(trades["entry_time"]), index.get_indexer(trades["exit_time"])))
    return {"signals_before_a_break_not_filled": int(((sig != 0) & follows).sum()), "trades_held_across_a_break": int(held)}


def totals(trades: pd.DataFrame, prefix: str = "") -> dict:
    return {f"{prefix}trades": len(trades), f"{prefix}net_per_trade": trades["pnl"].mean(),
            f"{prefix}total_net": trades["pnl"].sum()}


def session_rows(trades: pd.DataFrame) -> list:
    """Summarise trades by the fixed UTC session of the entry hour."""
    session = trades["entry_time"].dt.hour.map(lambda x: 0 if x < 7 else 1 if x < 13 else 2 if x < 21 else 3)
    return [{"group": ex.SESSION_NAMES[i], **totals(trades[session == i])} for i in sorted(session.unique())]


def regime_rows(df, trades, sims, always: dict) -> list:
    """Per regime: sides, always long and short, forced sides and the count-preserving permutation.

    All three regimes are listed; one with fewer than REGIME_MIN_TRADES strategy trades is untested.
    """
    mine = regimes(df, trades["entry_time"])
    theirs = {name: regimes(df, t["entry_time"]) for name, t in always.items()}
    direction = trades["dir"].to_numpy()
    names = ["rising", "falling", "sideways"] + (["unknown"] if "unknown" in mine else [])
    out = []
    for name in names:
        mask = mine == name
        t = trades[mask]
        row = {"group": name, **totals(t), "status": "descriptive" if len(t) >= REGIME_MIN_TRADES else "untested",
               **totals(t[t["dir"] == 1], "long_"), **totals(t[t["dir"] == -1], "short_")}
        for key, other in always.items():
            row.update(totals(other[theirs[key] == name], f"{key}_"))
        if len(t):
            sub = {side: sims[side][mask] for side in (1, -1)}
            observed, null = dd.permute(sub, direction[mask], N_PERM, params.SEEDS["perm"])
            row.update(forced_long_net_per_trade=sub[1].mean(), forced_short_net_per_trade=sub[-1].mean(),
                       count_perm_p95=np.percentile(null, 95),
                       count_perm_p=(1 + int((null >= observed).sum())) / (1 + len(null)))
        out.append(row)
    return out


def build_report(df, rows, sig, trades, model, meta, train, required, delta) -> dict:
    """Call inside ex.settings(). Primary and secondary results for the sample; every inferential figure is net."""
    n = len(trades)
    report = {"primary": {"trades": n, "required_trades": required}}
    primary = report["primary"]
    if n < 2:
        primary["decision"] = decide(n, required, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, delta)
        return report
    pnl = trades["pnl"].to_numpy()
    lo, hi = ex.block_mean_ci(pnl, BLOCK, N_BOOT)
    net_obs, _, perm_p = ex.perm_test(df, rows, sig, N_PERM, cost=ex.DYNAMIC_COST, **ENGINE)
    index = pd.Index(df["time"])
    entries = index.get_indexer(trades["entry_time"]) - 1                    # signal-bar positions
    atr = rows.set_index("time")["atr"].loc[df["time"].iloc[entries]].to_numpy()
    direction = trades["dir"].to_numpy()
    sims = dd.outcomes(df, entries, atr)
    if not np.allclose(np.where(direction == 1, sims[1], sims[-1]), pnl):
        raise RuntimeError("Independent simulation does not reproduce the trades")
    observed, null = dd.permute(sims, direction, N_PERM, params.SEEDS["perm"])
    p95 = float(np.percentile(null, 95))
    share = regime_share(df, trades)
    primary.update(net_per_trade=pnl.mean(), total_net=pnl.sum(), sd_per_trade=pnl.std(ddof=1),
                   gross_per_trade=(trades["pnl"] + trades["cost"]).mean(), mean_cost=trades["cost"].mean(),
                   net_ci_lo=lo, net_ci_hi=hi, net_perm_observed=net_obs, net_perm_p=perm_p,
                   count_perm_observed=observed, count_perm_p95=p95,
                   count_perm_p=(1 + int((null >= observed).sum())) / (1 + len(null)), largest_regime_share=share,
                   decision=decide(n, required, lo, hi, perm_p, observed, p95, share, delta),
                   first_entry=str(trades["entry_time"].iloc[0]), last_exit=str(trades["exit_time"].iloc[-1]))

    metrics = ex.summarize(trades)
    held = dd.holding_bars(df, trades)
    second = report["secondary"] = {
        "sides": dd.side_rows(df, trades, "strategy"),
        "max_drawdown": metrics["max_dd"], "net_over_maxdd": metrics["net_over_maxdd"],
        "profit_factor": metrics["profit_factor"], "win_rate": metrics["win_rate"],
        "net_per_bar_held": pnl.sum() / held.sum()}
    always = {}
    for side, name in ((1, "always_long"), (-1, "always_short")):
        t = always[name] = run(df, rows, np.full(len(rows), side))
        m = ex.summarize(t)
        second[name] = {"trades": len(t), "net_per_trade": m["net_per_trade"], "total_net": m["total_net"],
                        "max_drawdown": m["max_dd"], "net_per_bar_held": t["pnl"].sum() / dd.holding_bars(df, t).sum()}
        second["forced_" + ("long" if side == 1 else "short")] = {
            "trades": n, "net_per_trade": sims[side].mean(), "total_net": sims[side].sum()}
    high = run(df, rows, sig, slippage=params.SLIPPAGE_SENSITIVITY)
    h_lo, h_hi = ex.block_mean_ci(high["pnl"].to_numpy(), BLOCK, N_BOOT)
    second["high_slippage"] = {"slippage": params.SLIPPAGE_SENSITIVITY, "net_per_trade": high["pnl"].mean(),
                               "net_ci_lo": h_lo, "net_ci_hi": h_hi}

    lab = rows[rows["label"].notna()]                                        # AUCs need a label; trading rows do not
    y = (lab["label"] + 1).astype(int).to_numpy()
    second["auc"] = {}
    for name, P in ((MODEL, predict_probs(model, lab[FEATURE_COLS])), ("HourLookup", ex.hour_lookup_probs(train, lab))):
        vol, direc = ex.aucs(P, y)
        (v_lo, v_hi), (d_lo, d_hi) = ex.block_ci(P, y, AUC_BLOCK, AUC_BOOT)
        second["auc"][name] = {"volatility": vol, "volatility_ci": [v_lo, v_hi],
                               "direction": direc, "direction_ci": [d_lo, d_hi]}

    second["sessions"] = session_rows(trades)
    second["regimes"] = regime_rows(df, trades, sims, always)
    second["breaks"] = break_stats(df, rows, sig, trades)
    return report


def plain(obj):
    """Convert NumPy values to JSON types; non-finite numbers become null."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def trades_digest(trades: pd.DataFrame) -> str:
    """SHA-256 of the trade list with prices rounded to 6 decimals; equal on every platform if the trades are equal."""
    t = trades[["entry_time", "exit_time", "dir", "entry", "exit", "pnl"]].copy()
    t[["entry", "exit", "pnl"]] = t[["entry", "exit", "pnl"]].round(6)
    return hashlib.sha256(t.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


# ---------------------------------------------------------------- commands

def verify_frozen(record: dict, strict: bool, start: pd.Timestamp = None) -> None:
    """Exit with code 1 on any mismatch with the lock. strict adds the Git checks (evaluate); count only warns about them."""
    problems = [f"changed since the lock: {c}" for c in changes_since_lock(record)]
    if file_hash(HOLDOUT_DIR / "rehearsal.txt") != record["rehearsal_sha256"]:
        problems.append("rehearsal.txt differs from the lock")
    git_found = git_problems(start)
    if problems or (strict and git_found):
        raise SystemExit("Integrity check failed; no result is computed:\n  " + "\n  ".join(problems + (git_found if strict else [])))
    for item in git_found:
        print(f"WARNING: {item}")


def prepared_window(strict: bool):
    """Load the lock, bundle and data after the checks; return everything count and evaluate share."""
    record = read_lock()
    start, end = pd.Timestamp(record["start_utc"]), pd.Timestamp(record["end_utc"])
    verify_frozen(record, strict, start)
    model, meta = load_frozen(record)
    original, raw, conflicts, n_exports = load_data(record)
    return record, model, meta, original, raw, conflicts, n_exports, start, end


def count() -> None:
    """Print progress towards the end condition. Nothing about prices or results is shown or written."""
    record, model, meta, _, raw, conflicts, n_exports, start, end = prepared_window(strict=False)
    with ex.settings(TF, HORIZON):
        df, data = ex.prepare(raw, TF, require_label=False)
        _, _, trades, reached = take_sample(df, data, model, meta, start, end, record["required_trades"])
    status, met = end_condition(df, end, reached, trades)
    print(f"Holdout window: {start} to {end} (UTC)")
    print(f"Dated exports: {n_exports} | data through {df['time'].iloc[-1]} | conflicting duplicate bars: {conflicts}")
    print(f"Completed trades: {len(trades)} of {record['required_trades']} (Stage 1 check at {record['stage1_trades']})")
    print(f"End condition: {'met (' + status + ') at ' + str(met) if status else 'not met'}")


def evaluate(now: pd.Timestamp = None) -> None:
    """Compute and save the final report once the end condition is met. Every failed check exits with code 1."""
    now = utc_now() if now is None else now
    report_path = RUNTIME_DIR / "report.json"
    if report_path.exists():
        raise SystemExit(f"{report_path} already exists. The report is written once.")
    record, model, meta, original, raw, conflicts, n_exports, start, end = prepared_window(strict=True)
    with ex.settings(TF, HORIZON):
        df, data = ex.prepare(raw, TF, require_label=False)
        rows, sig, trades, reached = take_sample(df, data, model, meta, start, end, record["required_trades"])
        status, met = end_condition(df, end, reached, trades)
        if status is None:
            raise SystemExit(f"End condition not met ({len(trades)} of {record['required_trades']} completed trades, "
                             f"data through {df['time'].iloc[-1]}). No result is computed.")
        if now > met + pd.Timedelta(days=EVAL_WINDOW_DAYS):
            raise SystemExit(f"The end condition was met on {met}, more than {EVAL_WINDOW_DAYS} days ago. "
                             "The protocol allows no evaluation after that; record it in RESEARCH_LOG.md.")
        train, _, _ = ex.split3(ex.prepare(original, TF)[1], HORIZON)
        report = build_report(df, rows, sig, trades, model, meta, train, record["required_trades"], record["delta"])
    stage1 = execution_log.summarize(
        execution_log.read(RUNTIME_DIR / "exec_log.csv"), record["stage1_trades"],
        assumed_spread=float(original["spread"].median() * params.POINT), assumed_slippage=params.SLIPPAGE_ROUND_TRIP,
        max_spread=params.MAX_SPREAD_PRICE)
    report = {"end_condition": status, "end_condition_met": str(met), "evaluated_utc": str(now),
              "window": [record["start_utc"], record["end_utc"]], "data_through": str(df["time"].iloc[-1]),
              "dated_exports": n_exports, "conflicting_duplicate_bars": conflicts,
              "lock_json_sha256": file_hash(HOLDOUT_DIR / "lock.json"), "stage1_execution": stage1,
              "exports": read_export_log(record["original_data_sha256"]), **report}
    text = json.dumps(plain(report), indent=2)
    with report_path.open("x", encoding="utf-8", newline="\n") as f:       # "x": never overwrite
        f.write(text + "\n")
    with (RUNTIME_DIR / "trades.csv").open("x", encoding="utf-8", newline="\n") as f:
        trades.to_csv(f, index=False, lineterminator="\n")
    print(text)
    print(f"\nSaved {report_path} and trades.csv (both outside Git; copy them to a new commit after the evaluation).")


def stage1() -> None:
    """Summarise the first Demo orders: spread at the decision, slippage against the requested price, delay. No P&L."""
    record = read_lock()
    original = pd.read_parquet(ORIGINAL, columns=["spread"])
    out = execution_log.summarize(execution_log.read(RUNTIME_DIR / "exec_log.csv"), record["stage1_trades"],
                                  assumed_spread=float(original["spread"].median() * params.POINT),
                                  assumed_slippage=params.SLIPPAGE_ROUND_TRIP, max_spread=params.MAX_SPREAD_PRICE)
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    (RUNTIME_DIR / "stage1.json").write_text(json.dumps(plain(out), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(plain(out), indent=2))


def rehearsal_lines(original: pd.DataFrame, model, meta) -> tuple:
    """Run the whole evaluation on the examined test window under both engines and check it against the committed results."""
    with ex.settings(TF, HORIZON):
        df, full = ex.prepare(original, TF, require_label=False)
        _, lab = ex.prepare(original, TF)
        train, _, test = ex.split3(lab, HORIZON)
        start = test["time"].iloc[0]
        rows, sig, trades, _ = take_sample(df, full, model, meta, start, None, 10 ** 9)
        report = build_report(df, rows, sig, trades, model, meta, train, len(trades), DELTA)
        old_sig = ex.make_signal(predict_probs(model, test[FEATURE_COLS]), test, meta["thr"], meta["rmin"])
        old = ex.run_backtest(df, ex.frame(test, old_sig), ex.DYNAMIC_COST)           # the v2.1.1 engine, unchanged
        old_lo, old_hi = ex.block_mean_ci(old["pnl"].to_numpy(), BLOCK, N_BOOT)
    chosen = json.loads((ex.RES_DIR / "chosen.json").read_text(encoding="utf-8"))
    audit = pd.read_csv(ex.RES_DIR / "audit_h1_24_logreg.csv")
    audit = audit[audit["engine"] == "v2.2 causal"].set_index(["rule", "side"])
    p, s = report["primary"], report["secondary"]
    checks = [("v2.1.1 engine: trades", len(old), chosen["test_trades"]),
              ("v2.1.1 engine: net per trade", old["pnl"].mean(), chosen["net_per_trade"]),
              ("v2.1.1 engine: net CI", [old_lo, old_hi], chosen["net_ci"]),
              ("causal engine: trades", p["trades"], audit.loc[("strategy", "all"), "trades"]),
              ("causal engine: net per trade", p["net_per_trade"], audit.loc[("strategy", "all"), "net"]),
              ("causal engine: total net", p["total_net"], audit.loc[("strategy", "all"), "total"]),
              ("causal engine: net CI", [p["net_ci_lo"], p["net_ci_hi"]],
               [audit.loc[("strategy", "all"), "net_lo"], audit.loc[("strategy", "all"), "net_hi"]]),
              ("causal engine: max drawdown", s["max_drawdown"], audit.loc[("strategy", "all"), "max_dd"]),
              ("causal engine: long trades", s["sides"][1]["trades"], audit.loc[("strategy", "long"), "trades"]),
              ("causal engine: short trades", s["sides"][2]["trades"], audit.loc[("strategy", "short"), "trades"]),
              ("causal engine: always long total", s["always_long"]["total_net"], audit.loc[("always_long", "all"), "total"]),
              ("causal engine: always short total", s["always_short"]["total_net"], audit.loc[("always_short", "all"), "total"])]
    lines, failed = [], 0
    for name, got, want in checks:
        ok = np.allclose(got, want, rtol=0, atol=1e-6)
        failed += not ok
        lines.append(f"{'OK  ' if ok else 'FAIL'} {name}: {np.round(got, 4).tolist()} (committed {np.round(want, 4).tolist()})")
    lines += [f"Trades digest (SHA-256 of the rounded causal trade list): {trades_digest(trades)}",
              f"Net permutation p {p['net_perm_p']:.4f} | count-preserving p {p['count_perm_p']:.4f} | "
              f"largest regime share {p['largest_regime_share']:.2f}",
              f"State this window would receive if it were a holdout (illustration only): {p['decision']['state']}",
              f"Trades held across a break: {s['breaks']['trades_held_across_a_break']} | signals before a break not filled: "
              f"{s['breaks']['signals_before_a_break_not_filled']}",
              f"Data SHA-256 {meta['data_sha256']}", f"Code digest: {settings_digest()}"]
    lines.append(f"Rehearsal FAILED: {failed} of {len(checks)} checks differ. Do not lock." if failed
                 else f"Rehearsal passed: {len(checks)} of {len(checks)} checks reproduce the committed results.")
    return lines, failed


def rehearse(compare: bool = False) -> None:
    """Rehearse on the examined test window. With compare, check the committed rehearsal.txt instead of writing it."""
    if (HOLDOUT_DIR / "lock.json").exists():
        model, meta = load_frozen(read_lock())
    else:
        model, meta = source_model()
    if file_hash(ORIGINAL) != meta["data_sha256"]:
        raise SystemExit(f"{ORIGINAL} is not the file the bundle was fitted on.")
    lines, failed = rehearsal_lines(pd.read_parquet(ORIGINAL), model, meta)
    path = HOLDOUT_DIR / "rehearsal.txt"
    if compare:
        want = [x for x in path.read_text(encoding="utf-8").splitlines() if not x.startswith("Run:")]
        diff = [x for x in lines if x not in want] + [x for x in want if x not in lines]
        print("\n".join(lines))
        if diff or failed:
            raise SystemExit("This computer does not reproduce holdout_v2/rehearsal.txt:\n  " + "\n  ".join(diff))
        print(f"\nIdentical to the committed rehearsal.txt on {sys.platform} (Python {sys.version.split()[0]}).")
        return
    head = f"Run: {utc_now()} UTC | Python {sys.version.split()[0]} | {sys.platform}"
    text = "\n".join([head] + lines) + "\n"
    HOLDOUT_DIR.mkdir(exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    if failed:
        raise SystemExit(1)


def export() -> None:
    """Download M5 bars to a new dated file and record its hash. Sends no orders."""
    import MetaTrader5 as mt5
    import time
    import connector
    from data import check_quality, download_history
    read_lock()
    connector.connect()
    try:
        connector.ensure_symbol(config.SYMBOL)
        first = mt5.symbol_info_tick(config.SYMBOL)
        time.sleep(10)
        tick, now = mt5.symbol_info_tick(config.SYMBOL), utc_now()
        offset = "unmeasured"
        if tick.time_msc != first.time_msc:                      # only a live tick gives the offset
            server = pd.Timestamp(tick.time, unit="s")
            offset = str(round((server - now).total_seconds() / 3600))
        bars = download_history(config.SYMBOL, "M5", config.N_BARS)
    finally:
        connector.shutdown()
    check_quality(bars, "M5")
    record_export(bars, now, offset)


def record_export(bars: pd.DataFrame, now: pd.Timestamp, offset: str) -> Path:
    """Save one export under a new name and append it, with its hash-chain value, to runtime/exports.csv."""
    first = read_lock()["original_data_sha256"]
    log = read_export_log(first)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / f"{config.SYMBOL}_M5_{now:%Y%m%dT%H%M%S}Z.parquet"
    if path.exists():
        raise SystemExit(f"{path} already exists. Exports are never overwritten.")
    latest = max((pd.Timestamp(r["last_bar"]) for r in log), default=None)
    if latest is None and ORIGINAL.exists():
        latest = pd.read_parquet(ORIGINAL, columns=["time"])["time"].max()
    bars.to_parquet(path, index=False)
    sha = file_hash(path)
    chain = chain_value(log[-1]["chain"] if log else first, path.name, sha, str(now))
    row = [path.name, sha, str(now), str(bars["time"].min()), str(bars["time"].max()), len(bars), offset, chain]
    exports = RUNTIME_DIR / "exports.csv"
    new_file = not exports.exists()
    with exports.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new_file:
            w.writerow(EXPORT_COLS)
        w.writerow(row)
    print(f"Saved {path}\nSHA-256 {sha}\nChain value {chain}\n"
          "Not tracked by Git. Copy runtime/ somewhere safe and send the chain value to your supervisor now and then.")
    if latest is not None and bars["time"].min() > latest:
        print(f"WARNING: bars between {latest} and {bars['time'].min()} are missing. Export more often.")
    if offset == "unmeasured":
        print("WARNING: server offset not measured (no new tick). Run again while the market is open.")
    elif int(offset) != params.SERVER_UTC_OFFSET_HOURS:
        print(f"WARNING: measured offset {offset} h differs from params.py. Record this as a deviation.")
    return path


def log_run(mode: str, code) -> None:
    """Append one line to runtime/runs.log (UTC time, mode, commit, exit code)."""
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    commit = git("rev-parse", "--short", "HEAD")[1] or "no-git"
    with (RUNTIME_DIR / "runs.log").open("a", encoding="utf-8", newline="") as f:
        f.write(f"{utc_now()} | {mode} | {commit} | exit {code}\n")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["rehearse", "lock", "export", "count", "stage1", "evaluate"])
    ap.add_argument("--compare", action="store_true", help="with rehearse: compare with the committed rehearsal.txt")
    args = ap.parse_args(argv)
    code = 0
    try:
        if args.command == "lock":
            record = lock()
            print(f"Locked. Holdout start {record['start_utc']} UTC, calendar end {record['end_utc']} UTC.")
            print(f"model SHA-256 {record['model_sha256']}")
            print("Now, in this order, and change nothing else:\n  git add holdout_v2\n  git commit -m \"lock holdout protocol v2\"\n"
                  f"  git tag -a {TAG} -F holdout_v2\\runtime\\tag_message.txt\n  git push origin <branch> {TAG}\n"
                  f"The push must be at least {TAG_MARGIN_HOURS} hours before the start time.")
        elif args.command == "evaluate":
            evaluate()
        elif args.command == "rehearse":
            rehearse(args.compare)
        else:
            {"export": export, "count": count, "stage1": stage1}[args.command]()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
        log_run(args.command, code)
        sys.exit(code)
    log_run(args.command, code)


if __name__ == "__main__":
    main()
