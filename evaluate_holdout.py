"""Evaluate the frozen H1/24 LogReg configuration on the pre-specified holdout (HOLDOUT_PROTOCOL.md).

Usage:
  python evaluate_holdout.py rehearse   # already-examined test window; must reproduce results/
  python evaluate_holdout.py lock       # once, after export_model.py; writes holdout/
  python evaluate_holdout.py export     # Windows + MT5: save a new dated raw export (reads market data only)
  python evaluate_holdout.py count      # number of completed trades; shows and stores no price result
  python evaluate_holdout.py evaluate   # refuses until the end condition is met

All values are USD per ounce.
"""
import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
import directional_decomposition as dd
import experiments as ex
import params
import signals
from features import FEATURE_COLS, build_features
from signals import BOT_META, BOT_MODEL, predict_probs

TF, HORIZON, MODEL, THR, RMIN = "H1", 24, "LogReg", 0.40, 0.0
DELTA = 3.0                     # smallest net effect of interest per trade
REQUIRED_TRADES = 554           # 80% power for DELTA, see POSTHOC_RISK_POWER.md
CALENDAR_MONTHS = 24
BLOCK, N_BOOT, N_PERM, AUC_BOOT = 5, 5000, 1000, 500
AUC_BLOCK = max(48, 4 * HORIZON)
REGIME_DAYS, REGIME_CUT, REGIME_MIN_TRADES = 20, 0.03, 100

HOLDOUT_DIR = config.BASE_DIR / "holdout"
EXPORT_DIR = config.DATA_DIR / "holdout"
ORIGINAL = config.DATA_DIR / f"{config.SYMBOL}_M5.parquet"
EXPORT_COLS = ["file", "sha256", "exported_utc", "first_bar", "last_bar", "bars", "offset_hours"]
CODE_FILES = ["backtest.py", "clean.py", "directional_decomposition.py", "evaluate_holdout.py",
              "experiments.py", "features.py", "labels.py", "signals.py"]
FROZEN_PARAMS = ["SERVER_UTC_OFFSET_HOURS", "TRAIN_FRAC", "VAL_FRAC", "SLIPPAGE_ROUND_TRIP",
                 "SLIPPAGE_SENSITIVITY", "GAP_MIN_HOURS", "POINT", "SPREAD_FLOOR_POINTS", "SEEDS"]
FROZEN_PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib"]


# ---------------------------------------------------------------- files and lock

def file_hash(path: Path) -> str:
    """Return the SHA-256 of the file bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hash(path: Path) -> str:
    """Return the SHA-256 of a source file with line endings normalised (Git on Windows may use CRLF)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def next_monday(now: pd.Timestamp) -> pd.Timestamp:
    """Return 00:00 UTC of the first Monday strictly after now (naive UTC)."""
    day = now.normalize()
    return day + pd.Timedelta(days=7 - day.day_of_week)


def utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)).floor("s")


def current_settings() -> dict:
    """Return code hashes, frozen parameters and package versions of this checkout."""
    base = Path(__file__).parent
    return {"code_sha256": {f: code_hash(base / f) for f in CODE_FILES},
            "params": json.loads(json.dumps({k: getattr(params, k) for k in FROZEN_PARAMS})),
            "packages": {p: version(p) for p in FROZEN_PACKAGES}}


def changes_since_lock(lock: dict) -> list:
    """Return a description of every frozen item that differs from the lock."""
    now, out = current_settings(), []
    for group, values in now.items():
        for key, value in values.items():
            if lock[group].get(key) != value:
                out.append(f"{group}: {key}")
    return out


def check_meta(meta: dict) -> None:
    """Refuse to lock a bundle that is not the pre-specified configuration."""
    k = math.sqrt(HORIZON / 12)
    expected = {"symbol": config.SYMBOL, "model": MODEL, "timeframe": TF, "horizon_bars": HORIZON,
                "thr": THR, "rmin": RMIN, "features": FEATURE_COLS,
                "matches_results": True, "selected_on_validation": True}
    wrong = [key for key, value in expected.items() if meta.get(key) != value]
    wrong += [key for key in ("atr_k", "sl_atr", "tp_atr") if not np.isclose(meta.get(key, np.nan), k)]
    if wrong:
        raise SystemExit(f"The exported bundle is not the frozen configuration; differs in: {', '.join(wrong)}")


def lock(now: pd.Timestamp = None) -> dict:
    """Copy the exported bundle to holdout/ and record hashes, settings and the window."""
    path = HOLDOUT_DIR / "lock.json"
    if path.exists():
        raise SystemExit(f"{path} already exists. A lock is never overwritten.")
    meta_src, model_src = signals.MODEL_DIR / BOT_META, signals.MODEL_DIR / BOT_MODEL
    if not meta_src.exists() or not model_src.exists():
        raise SystemExit("Run python export_model.py --tf H1 --horizon 24 --model LogReg first.")
    meta = json.loads(meta_src.read_text(encoding="utf-8"))
    check_meta(meta)
    if file_hash(ORIGINAL) != meta["data_sha256"]:
        raise SystemExit(f"{ORIGINAL} is not the file the bundle was fitted on.")
    now = utc_now() if now is None else now
    start = next_monday(now)
    HOLDOUT_DIR.mkdir(exist_ok=True)
    shutil.copyfile(model_src, HOLDOUT_DIR / "model.joblib")
    shutil.copyfile(meta_src, HOLDOUT_DIR / "model_meta.json")
    record = {"created_utc": str(now), "start_utc": str(start),
              "end_utc": str(start + pd.DateOffset(months=CALENDAR_MONTHS)),
              "delta": DELTA, "required_trades": REQUIRED_TRADES,
              "original_data_sha256": meta["data_sha256"],
              "model_sha256": file_hash(HOLDOUT_DIR / "model.joblib"),
              "meta_sha256": file_hash(HOLDOUT_DIR / "model_meta.json"), **current_settings()}
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    log = HOLDOUT_DIR / "exports.csv"
    if not log.exists():
        log.write_text(",".join(EXPORT_COLS) + "\n", encoding="utf-8", newline="\n")
    return record


def read_lock() -> dict:
    path = HOLDOUT_DIR / "lock.json"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run python evaluate_holdout.py lock first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_frozen(record: dict):
    """Return (model, meta) after verifying their hashes against the lock."""
    model_path, meta_path = HOLDOUT_DIR / "model.joblib", HOLDOUT_DIR / "model_meta.json"
    if file_hash(model_path) != record["model_sha256"] or file_hash(meta_path) != record["meta_sha256"]:
        raise SystemExit("The files in holdout/ do not match the hashes in lock.json.")
    return joblib.load(model_path), json.loads(meta_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- data

def read_export_log() -> list:
    path = HOLDOUT_DIR / "exports.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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
    for row in read_export_log():
        path = EXPORT_DIR / row["file"]
        if not path.exists():
            raise SystemExit(f"{path} is listed in holdout/exports.csv but missing.")
        if file_hash(path) != row["sha256"]:
            raise SystemExit(f"{path} does not match its recorded SHA-256.")
        frames.append(pd.read_parquet(path))
    merged, conflicts = merge_exports(frames)
    return original, merged, conflicts, len(frames) - 1


# ---------------------------------------------------------------- trades

def window_rows(df: pd.DataFrame, data: pd.DataFrame, start, end) -> pd.DataFrame:
    """Return signal rows from start whose whole holding window opens before end (None: no limit)."""
    rows = data[data["time"] >= start]
    if end is not None and len(rows):
        pos = pd.Index(df["time"]).get_indexer(rows["time"])
        rows = rows[df["time"].to_numpy()[pos + params.HORIZON_BARS] < np.datetime64(end)]
    return rows.reset_index(drop=True)


def take_sample(df, data, model, meta, start, end, required):
    """Call inside ex.settings(). Return (signal rows, signals, trades, reached).

    The sample is every completed trade in the window, cut after the required number. Rows and signals
    are cut at the signal bar of the last trade in that case.
    """
    rows = window_rows(df, data, start, end)
    if len(rows) == 0:
        empty = ex.run_backtest(df, ex.frame(rows, np.zeros(0, int)), ex.DYNAMIC_COST)
        return rows, np.zeros(0, int), empty, False
    sig = ex.make_signal(predict_probs(model, rows[FEATURE_COLS]), rows, meta["thr"], meta["rmin"])
    trades = ex.run_backtest(df, ex.frame(rows, sig), ex.DYNAMIC_COST)
    reached = len(trades) >= required
    if reached:
        trades = trades.iloc[:required].reset_index(drop=True)
        entry = pd.Index(df["time"]).get_loc(trades["entry_time"].iloc[-1])
        keep = (rows["time"] <= df["time"].iloc[entry - 1]).to_numpy()
        rows, sig = rows[keep].reset_index(drop=True), sig[keep]
    return rows, sig, trades, reached


def end_condition(df: pd.DataFrame, end, reached: bool):
    """Return 'required_trades', 'calendar' or None."""
    if reached:
        return "required_trades"
    if end is not None and len(df) and df["time"].iloc[-1] >= end:
        return "calendar"
    return None


# ---------------------------------------------------------------- statistics

def decide(n, required, ci_lo, ci_hi, perm_p, observed, null_p95, delta=DELTA) -> list:
    """Apply the decision rules of the protocol; every claim that applies is returned."""
    claims = []
    if n >= required:
        if ci_lo > 0 and perm_p < 0.05:
            claims.append("net edge on the holdout")
            if observed > null_p95:
                claims.append("timing skill")
        if ci_hi < delta:
            claims.append(f"an effect of {delta:g} USD/oz or larger is not supported")
    return claims or ["inconclusive"]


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


def gap_skipped(df, model, meta, start, end, last_time) -> int:
    """Count model signals on bars whose holding window contains a flagged gap (any position state)."""
    feats = build_features(df)
    n_h = params.HORIZON_BARS
    gaps = df["gap_before"].to_numpy()
    times = df["time"].to_numpy()
    pos = [p for p in range(len(df) - n_h)
           if times[p] >= np.datetime64(start) and gaps[p + 1: p + n_h + 1].any()
           and (end is None or times[p + n_h] < np.datetime64(end))
           and (last_time is None or times[p] <= np.datetime64(last_time))]
    if not pos:
        return 0
    rows = pd.concat([feats.iloc[pos], df.iloc[pos][["time", "spread"]]], axis=1)
    rows[FEATURE_COLS] = rows[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    rows = rows.dropna(subset=FEATURE_COLS + ["atr"])
    if len(rows) == 0:
        return 0
    sig = ex.make_signal(predict_probs(model, rows[FEATURE_COLS]), rows, meta["thr"], meta["rmin"])
    return int((sig != 0).sum())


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


def build_report(df, rows, sig, trades, model, meta, train, start, end, required, delta, reached) -> dict:
    """Call inside ex.settings(). Primary and secondary results for the sample."""
    n = len(trades)
    report = {"primary": {"trades": n, "required_trades": required}}
    primary = report["primary"]
    if n < 2:
        primary["claims"] = ["inconclusive"]
        return report
    pnl = trades["pnl"].to_numpy()
    lo, hi = ex.block_mean_ci(pnl, BLOCK, N_BOOT)
    gross_obs, _, perm_p = ex.perm_test(df, rows, sig, N_PERM)
    index = pd.Index(df["time"])
    entries = index.get_indexer(trades["entry_time"]) - 1                    # signal-bar positions
    atr = rows.set_index("time")["atr"].loc[df["time"].iloc[entries]].to_numpy()
    direction = trades["dir"].to_numpy()
    sims = dd.outcomes(df, entries, atr)
    if not np.allclose(np.where(direction == 1, sims[1], sims[-1]), pnl):
        raise RuntimeError("Independent simulation does not reproduce the trades")
    observed, null = dd.permute(sims, direction, N_PERM, params.SEEDS["perm"])
    p95 = float(np.percentile(null, 95))
    primary.update(net_per_trade=pnl.mean(), total_net=pnl.sum(), sd_per_trade=pnl.std(ddof=1),
                   gross_per_trade=(trades["pnl"] + trades["cost"]).mean(), mean_cost=trades["cost"].mean(),
                   net_ci_lo=lo, net_ci_hi=hi, perm_gross_observed=gross_obs, perm_p=perm_p,
                   count_perm_observed=observed, count_perm_p95=p95,
                   count_perm_p=(1 + int((null >= observed).sum())) / (1 + len(null)),
                   claims=decide(n, required, lo, hi, perm_p, observed, p95, delta),
                   first_entry=str(trades["entry_time"].iloc[0]), last_exit=str(trades["exit_time"].iloc[-1]))

    metrics = ex.summarize(trades)
    held = dd.holding_bars(df, trades)
    second = report["secondary"] = {
        "sides": dd.side_rows(df, trades, "strategy"),
        "max_drawdown": metrics["max_dd"], "profit_factor": metrics["profit_factor"],
        "win_rate": metrics["win_rate"], "net_per_bar_held": pnl.sum() / held.sum()}
    always = {}
    for side, name in ((1, "always_long"), (-1, "always_short")):
        t = always[name] = ex.run_backtest(df, ex.frame(rows, np.full(len(rows), side)), ex.DYNAMIC_COST)
        m = ex.summarize(t)
        second[name] = {"trades": len(t), "net_per_trade": m["net_per_trade"], "total_net": m["total_net"],
                        "max_drawdown": m["max_dd"], "net_per_bar_held": t["pnl"].sum() / dd.holding_bars(df, t).sum()}
        second["forced_" + ("long" if side == 1 else "short")] = {
            "trades": n, "net_per_trade": sims[side].mean(), "total_net": sims[side].sum()}
    high = ex.run_backtest(df, ex.frame(rows, sig), ex.DYNAMIC_COST, slippage=params.SLIPPAGE_SENSITIVITY)
    h_lo, h_hi = ex.block_mean_ci(high["pnl"].to_numpy(), BLOCK, N_BOOT)
    second["high_slippage"] = {"slippage": params.SLIPPAGE_SENSITIVITY, "net_per_trade": high["pnl"].mean(),
                               "net_ci_lo": h_lo, "net_ci_hi": h_hi}

    y = (rows["label"] + 1).astype(int).to_numpy()
    second["auc"] = {}
    for name, P in ((MODEL, predict_probs(model, rows[FEATURE_COLS])), ("HourLookup", ex.hour_lookup_probs(train, rows))):
        vol, direc = ex.aucs(P, y)
        (v_lo, v_hi), (d_lo, d_hi) = ex.block_ci(P, y, AUC_BLOCK, AUC_BOOT)
        second["auc"][name] = {"volatility": vol, "volatility_ci": [v_lo, v_hi],
                               "direction": direc, "direction_ci": [d_lo, d_hi]}

    second["sessions"] = session_rows(trades)
    second["regimes"] = regime_rows(df, trades, sims, always)
    second["signals_skipped_for_gaps"] = gap_skipped(df, model, meta, start, end,
                                                     rows["time"].iloc[-1] if reached else None)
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


# ---------------------------------------------------------------- commands

def prepared_window():
    """Load the lock, bundle and data; return everything count and evaluate share."""
    record = read_lock()
    model, meta = load_frozen(record)
    original, raw, conflicts, n_exports = load_data(record)
    start, end = pd.Timestamp(record["start_utc"]), pd.Timestamp(record["end_utc"])
    return record, model, meta, original, raw, conflicts, n_exports, start, end


def count() -> None:
    """Print progress towards the end condition. Nothing about prices or results is shown or written."""
    record, model, meta, _, raw, conflicts, n_exports, start, end = prepared_window()
    with ex.settings(TF, HORIZON):
        df, data = ex.prepare(raw, TF)
        _, _, trades, reached = take_sample(df, data, model, meta, start, end, record["required_trades"])
    status = end_condition(df, end, reached)
    print(f"Holdout window: {start} to {end} (UTC)")
    print(f"Dated exports: {n_exports} | data through {df['time'].iloc[-1]} | conflicting duplicate bars: {conflicts}")
    print(f"Completed trades: {len(trades)} of {record['required_trades']}")
    print(f"End condition: {'met (' + status + ')' if status else 'not met'}")
    for item in changes_since_lock(record):
        print(f"WARNING: changed since the lock -> {item}")


def evaluate(acknowledge_changes: bool = False) -> None:
    """Compute and save the final report once the end condition is met."""
    record, model, meta, original, raw, conflicts, n_exports, start, end = prepared_window()
    changed = changes_since_lock(record)
    with ex.settings(TF, HORIZON):
        df, data = ex.prepare(raw, TF)
        rows, sig, trades, reached = take_sample(df, data, model, meta, start, end, record["required_trades"])
        status = end_condition(df, end, reached)
        if status is None:
            raise SystemExit(f"End condition not met ({len(trades)} of {record['required_trades']} completed trades, "
                             f"data through {df['time'].iloc[-1]}). No result is computed.")
        if changed and not acknowledge_changes:
            raise SystemExit("Frozen items changed since the lock:\n  " + "\n  ".join(changed) +
                             "\nCheck out the lock tag, or log the deviation and use --acknowledge-changes.")
        train, _, _ = ex.split3(ex.prepare(original, TF)[1], HORIZON)
        report = build_report(df, rows, sig, trades, model, meta, train, start, end,
                              record["required_trades"], record["delta"], reached)
    report = {"end_condition": status, "window": [record["start_utc"], record["end_utc"]],
              "data_through": str(df["time"].iloc[-1]), "dated_exports": n_exports,
              "conflicting_duplicate_bars": conflicts, "changed_since_lock": changed,
              "exports": read_export_log(), **report}
    text = json.dumps(plain(report), indent=2)
    (HOLDOUT_DIR / "report.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    trades.to_csv(HOLDOUT_DIR / "trades.csv", index=False)
    print(text)
    print(f"\nSaved {HOLDOUT_DIR / 'report.json'} and trades.csv")


def rehearse() -> None:
    """Run the whole evaluation on the examined test window and compare it with the committed results."""
    if (HOLDOUT_DIR / "lock.json").exists():
        model, meta = load_frozen(read_lock())
    else:
        model, meta = signals.load_bundle()
    check_meta(meta)
    if file_hash(ORIGINAL) != meta["data_sha256"]:
        raise SystemExit(f"{ORIGINAL} is not the file the bundle was fitted on.")
    original = pd.read_parquet(ORIGINAL)
    with ex.settings(TF, HORIZON):
        df, data = ex.prepare(original, TF)
        train, _, test = ex.split3(data, HORIZON)
        start = test["time"].iloc[0]
        rows, sig, trades, reached = take_sample(df, data, model, meta, start, None, 10 ** 9)
        report = build_report(df, rows, sig, trades, model, meta, train, start, None, len(trades), DELTA, False)
    chosen = json.loads((ex.RES_DIR / "chosen.json").read_text(encoding="utf-8"))
    table = pd.read_csv(ex.RES_DIR / "directional_decomposition.csv").set_index(["group", "side"])
    p, s = report["primary"], report["secondary"]
    auc = s["auc"][MODEL]
    checks = [("trades", p["trades"], chosen["test_trades"]),
              ("net per trade", p["net_per_trade"], chosen["net_per_trade"]),
              ("net CI", [p["net_ci_lo"], p["net_ci_hi"]], chosen["net_ci"]),
              ("direction permutation p", p["perm_p"], chosen["perm_p"]),
              ("count-preserving p", p["count_perm_p"], table.loc[("permutation_net", "all"), "p_value"]),
              ("count-preserving p95", p["count_perm_p95"], table.loc[("permutation_net", "all"), "null_p95"]),
              ("always long total", s["always_long"]["total_net"], table.loc[("always_long", "all"), "total_net"]),
              ("always short total", s["always_short"]["total_net"], table.loc[("always_short", "all"), "total_net"]),
              ("net CI at 0.10 slippage", [s["high_slippage"]["net_ci_lo"], s["high_slippage"]["net_ci_hi"]],
               chosen["net_ci_high_slip"]),
              ("volatility AUC CI", auc["volatility_ci"], chosen["auc_vol_ci"]),
              ("direction AUC CI", auc["direction_ci"], chosen["auc_dir_ci"])]
    lines = [f"Rehearsal on the examined test window | {utc_now()} UTC | Python {sys.version.split()[0]} | {sys.platform}",
             f"Data SHA-256 {meta['data_sha256']}"]
    failed = 0
    for name, got, want in checks:
        ok = np.allclose(got, want, rtol=0, atol=1e-6)
        failed += not ok
        lines.append(f"{'OK  ' if ok else 'FAIL'} {name}: {np.round(got, 3).tolist()} "
                     f"(committed {np.round(want, 3).tolist()})")
    lines.append(f"Claims on this already-examined window (illustration only): {', '.join(p['claims'])}")
    lines.append(f"Signals skipped for gaps: {s['signals_skipped_for_gaps']} | "
                 f"trades by regime: {', '.join(r['group'] + ' ' + str(r['trades']) for r in s['regimes'])}")
    lines.append(f"Rehearsal FAILED: {failed} of {len(checks)} checks differ. Do not lock." if failed
                 else f"Rehearsal passed: {len(checks)} of {len(checks)} checks reproduce results/.")
    text = "\n".join(lines) + "\n"
    HOLDOUT_DIR.mkdir(exist_ok=True)
    (HOLDOUT_DIR / "rehearsal.txt").write_text(text, encoding="utf-8", newline="\n")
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
    """Save one export under a new name and append it to holdout/exports.csv."""
    log = read_export_log()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / f"{config.SYMBOL}_M5_{now:%Y%m%dT%H%M%S}Z.parquet"
    if path.exists():
        raise SystemExit(f"{path} already exists. Exports are never overwritten.")
    latest = max((pd.Timestamp(r["last_bar"]) for r in log), default=None)
    if latest is None and ORIGINAL.exists():
        latest = pd.read_parquet(ORIGINAL, columns=["time"])["time"].max()
    bars.to_parquet(path, index=False)
    row = [path.name, file_hash(path), str(now), str(bars["time"].min()), str(bars["time"].max()), len(bars), offset]
    with (HOLDOUT_DIR / "exports.csv").open("a", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow(row)
    print(f"Saved {path}\nSHA-256 {row[1]}\nRecorded in holdout/exports.csv (commit that file).")
    if latest is not None and bars["time"].min() > latest:
        print(f"WARNING: bars between {latest} and {bars['time'].min()} are missing. Export more often.")
    if offset == "unmeasured":
        print("WARNING: server offset not measured (no new tick). Run again while the market is open.")
    elif int(offset) != params.SERVER_UTC_OFFSET_HOURS:
        print(f"WARNING: measured offset {offset} h differs from params.py. Record this as a deviation.")
    return path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["rehearse", "lock", "export", "count", "evaluate"])
    ap.add_argument("--acknowledge-changes", action="store_true",
                    help="evaluate although frozen items differ; they are listed in the report")
    args = ap.parse_args(argv)
    if args.command == "lock":
        record = lock()
        print(f"Locked. Holdout start {record['start_utc']} UTC, calendar end {record['end_utc']} UTC.")
        print(f"model SHA-256 {record['model_sha256']}\nCommit holdout/, tag and push BEFORE the start time.")
    elif args.command == "evaluate":
        evaluate(args.acknowledge_changes)
    else:
        {"rehearse": rehearse, "export": export, "count": count}[args.command]()


if __name__ == "__main__":
    sys.exit(main())
