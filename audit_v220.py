"""Post-hoc engine audit: the v2.1.1 engine against the v2.2 causal engine on the same data.

POST-HOC AND DESCRIPTIVE. The test window was examined before; nothing here selects a model, a threshold or a rule from it.
The v2.1.1 columns reproduce results/experiment_table.csv. The causal columns use the same fitted models and the same
(thr, rmin) as v2.1.1 ("frozen"), evaluated on every row with valid features and held through breaks (gap_guard.py).
The re-selected columns show what validation alone would choose under the causal engine; they are reported, not used.

Writes results/audit_v211_vs_v220.csv (all candidates), results/audit_h1_24_logreg.csv (the selected configuration)
and results/audit_walk_forward.csv (walk-forward layouts with their overlap with the validation window).
Run on Linux like the committed results:  python audit_v220.py
"""
import argparse

import numpy as np
import pandas as pd

import experiments as ex
import params
from features import FEATURE_COLS
from signals import make_signal, predict_probs

CAUSAL = dict(causal=True, lookback=0)


def trade_rows(full: pd.DataFrame, part: pd.DataFrame, last: bool) -> pd.DataFrame:
    """Rows with valid features inside the time span of a labelled split (test runs to the end of the data)."""
    lo = part["time"].iloc[0]
    sel = full["time"] >= lo if last else (full["time"] >= lo) & (full["time"] <= part["time"].iloc[-1])
    return full[sel].reset_index(drop=True)


def stats(t: pd.DataFrame, prefix: str, ci_boot=None) -> dict:
    m = ex.summarize(t)
    out = {f"{prefix}trades": m["trades"], f"{prefix}net": m["net_per_trade"], f"{prefix}tstat": m["tstat"],
           f"{prefix}total": m["total_net"], f"{prefix}max_dd": m["max_dd"], f"{prefix}net_over_dd": m["net_over_maxdd"]}
    if ci_boot and len(t) >= 2:
        out[f"{prefix}net_lo"], out[f"{prefix}net_hi"] = ex.block_mean_ci(t["pnl"].to_numpy(), 5, ci_boot)
    return out


def audit_config(raw, tf, h, ci_boot):
    rows = []
    with ex.settings(tf, h):
        df, data = ex.prepare(raw, tf)
        _, full = ex.prepare(raw, tf, require_label=False)
        tr, va, te = ex.split3(data, h)
        parts = {"val": (va, trade_rows(full, va, False)), "test": (te, trade_rows(full, te, True))}
        for name in ex.MODELS:
            m = ex.fit_model(name, tr, va)
            P_lab = {s: predict_probs(m, p[0][FEATURE_COLS]) for s, p in parts.items()}
            P_all = {s: predict_probs(m, p[1][FEATURE_COLS]) for s, p in parts.items()}
            thr, rmin, fb = ex.select_params(P_lab["val"], va, df, ex.DYNAMIC_COST)              # v2.1.1 selection
            # what validation alone would pick under the causal engine
            best = None
            for t_ in params.THR_GRID:
                for r_ in ex.RMIN_GRID:
                    tt = ex.run_backtest(df, ex.frame(parts["val"][1], make_signal(P_all["val"], parts["val"][1], t_, r_)),
                                         ex.DYNAMIC_COST, **CAUSAL)
                    if len(tt) >= ex.MIN_TRADES_SEL:
                        ts = ex.tstat(tt["pnl"])
                        if best is None or ts > best[0]:
                            best = (ts, t_, r_)
            c_thr, c_rmin = (best[1], best[2]) if best else (np.nan, np.nan)
            for s, (lab, allr) in parts.items():
                old = ex.run_backtest(df, ex.frame(lab, make_signal(P_lab[s], lab, thr, rmin)), ex.DYNAMIC_COST)
                new = ex.run_backtest(df, ex.frame(allr, make_signal(P_all[s], allr, thr, rmin)), ex.DYNAMIC_COST, **CAUSAL)
                row = {"tf": tf, "horizon": h, "strategy": name, "split": s, "thr_v211": thr, "rmin_v211": rmin,
                       "rows_v211": len(lab), "rows_causal": len(allr), **stats(old, "v211_", ci_boot if s == "test" else None),
                       **stats(new, "frozen_", ci_boot if s == "test" else None),
                       "reselected_thr": c_thr, "reselected_rmin": c_rmin}
                if best:
                    new2 = ex.run_backtest(df, ex.frame(allr, make_signal(P_all[s], allr, c_thr, c_rmin)), ex.DYNAMIC_COST, **CAUSAL)
                    row.update(stats(new2, "reselected_"))
                rows.append(row)
    return rows


def selected_detail(raw, ci_boot):
    """H1/24 LogReg: strategy and always-long/short under both engines, by side, with the starting-equity drawdown."""
    rows = []
    with ex.settings("H1", 24):
        df, data = ex.prepare(raw, "H1")
        _, full = ex.prepare(raw, "H1", require_label=False)
        tr, va, te = ex.split3(data, 24)
        m = ex.fit_model("LogReg", tr, va)
        thr, rmin, _ = ex.select_params(predict_probs(m, va[FEATURE_COLS]), va, df, ex.DYNAMIC_COST)
        allr = trade_rows(full, te, True)
        engines = {"v2.1.1": (te, {}), "v2.2 causal": (allr, CAUSAL)}
        for label, (r, kw) in engines.items():
            sig = make_signal(predict_probs(m, r[FEATURE_COLS]), r, thr, rmin)
            variants = {"strategy": ex.run_backtest(df, ex.frame(r, sig), ex.DYNAMIC_COST, **kw),
                        "always_long": ex.run_backtest(df, ex.frame(r, np.full(len(r), 1)), ex.DYNAMIC_COST, **kw),
                        "always_short": ex.run_backtest(df, ex.frame(r, np.full(len(r), -1)), ex.DYNAMIC_COST, **kw)}
            for name, t in variants.items():
                rows.append({"engine": label, "rule": name, "side": "all", "rows": len(r), **stats(t, "", ci_boot)})
                if name == "strategy":
                    for side, sname in ((1, "long"), (-1, "short")):
                        rows.append({"engine": label, "rule": name, "side": sname, "rows": len(r), **stats(t[t["dir"] == side], "")})
    return rows


def walk_forward_detail(raw):
    """Walk-forward of H1/24 LogReg with the v2.1 layout and with folds inside the test window (v2.1.1 engine, labelled rows)."""
    out = []
    with ex.settings("H1", 24):
        df, data = ex.prepare(raw, "H1")
        for label, frac, fn in (("v2.1 layout (start 0.50)", 0.5, ex.walk_forward),
                                ("folds inside the test window (start 0.85)", params.TRAIN_FRAC + params.VAL_FRAC, ex.walk_forward_oos)):
            folds, trades = fn(data, df, "LogReg", ex.DYNAMIC_COST, 5)
            folds.insert(0, "layout", label)
            folds["overlap_with_validation_pct"] = ex.fold_overlap(data, 5, frac, 24)
            out.append(folds)
    return pd.concat(out, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ci-boot", type=int, default=5000)
    ap.add_argument("--only", help="comma list like H1/24 to restrict the grid (testing)")
    args = ap.parse_args()
    raw = ex.load_raw()
    cfgs = [(tf, h) for tf in ("M5", "M15", "H1") for h in (6, 12, 24)]
    if args.only:
        keep = set(args.only.split(","))
        cfgs = [c for c in cfgs if f"{c[0]}/{c[1]}" in keep]
    rows = []
    for tf, h in cfgs:
        rows += audit_config(raw, tf, h, args.ci_boot)
        print(f"audited {tf}/{h}", flush=True)
    ex.RES_DIR.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(ex.RES_DIR / "audit_v211_vs_v220.csv", index=False)
    if not args.only or "H1/24" in args.only:
        pd.DataFrame(selected_detail(raw, args.ci_boot)).to_csv(ex.RES_DIR / "audit_h1_24_logreg.csv", index=False)
        walk_forward_detail(raw).to_csv(ex.RES_DIR / "audit_walk_forward.csv", index=False)
    # the v2.1.1 columns must reproduce the committed table
    ref = pd.read_csv(ex.RES_DIR / "experiment_table.csv")
    ref = ref[ref.strategy.isin(ex.MODELS)].set_index(["tf", "horizon", "strategy", "split"])
    chk = table.set_index(["tf", "horizon", "strategy", "split"])
    both = chk.index.intersection(ref.index)
    diff = (chk.loc[both, "v211_net"].fillna(0) - ref.loc[both, "net_per_trade"].fillna(0)).abs().max()
    same_n = (chk.loc[both, "v211_trades"] == ref.loc[both, "trades"].fillna(0)).all()
    print(f"v2.1.1 columns against experiment_table.csv: max |net difference| = {diff:.2e}, trade counts equal = {same_n}")


if __name__ == "__main__":
    main()
