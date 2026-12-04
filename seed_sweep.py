"""Seed sensitivity of every LightGBM configuration, compared with the 20-seed ensemble.

Outputs (results/): seed_sweep.csv, seed_summary.csv, seed_selection.csv.
Selection uses validation only; test columns are descriptive.
"""
import warnings

import numpy as np
import pandas as pd

import experiments as ex
import params
from ensemble import SeedEnsemble, fit_lgbm
from features import FEATURE_COLS
from manifest import write_manifest
from signals import predict_probs

warnings.filterwarnings("ignore")


def evaluate(model, df, va, te):
    """Select threshold and filter on validation, then score validation and test."""
    probs = {"val": predict_probs(model, va[FEATURE_COLS]), "test": predict_probs(model, te[FEATURE_COLS])}
    thr, rmin, fallback = ex.select_params(probs["val"], va, df, None)
    row = {"thr": thr, "rmin": rmin, "fallback": fallback}
    for split, ds in (("val", va), ("test", te)):
        trades = ex.run_backtest(df, ex.frame(ds, ex.make_signal(probs[split], ds, thr, rmin, None)), None)
        auc_vol, auc_dir = ex.aucs(probs[split], (ds["label"] + 1).astype(int).values)
        row.update({f"{split}_trades": len(trades),
                    f"{split}_net_per_trade": trades["pnl"].mean() if len(trades) else np.nan,
                    f"{split}_tstat": ex.tstat(trades["pnl"]) if len(trades) > 1 else np.nan,
                    f"{split}_auc_vol": auc_vol, f"{split}_auc_dir": auc_dir})
    return row


def summarise(sweep: pd.DataFrame) -> pd.DataFrame:
    """Median, range and positive share across single seeds, next to the ensemble value."""
    rows = []
    for (tf, h), group in sweep.groupby(["tf", "horizon"], sort=False):
        single, ens = group[group.seed != "ensemble"], group[group.seed == "ensemble"].iloc[0]
        for metric in ("val_tstat", "test_trades", "test_net_per_trade", "test_auc_vol", "test_auc_dir"):
            x = single[metric].astype(float)
            rows.append({"tf": tf, "horizon": h, "metric": metric, "seeds": len(x), "seeds_with_value": int(x.notna().sum()),
                         "median": x.median(), "min": x.min(), "max": x.max(),
                         "positive_fraction": float((x > 0).mean()) if metric == "test_net_per_trade" else np.nan,
                         "ensemble": ens[metric]})
    return pd.DataFrame(rows)


def select_per_seed(sweep: pd.DataFrame, logreg: pd.DataFrame) -> pd.DataFrame:
    """Which candidate would have been chosen on validation had one seed (or the ensemble) been used."""
    rows = []
    for seed, group in sweep.groupby("seed", sort=False):
        cand = pd.concat([group.assign(strategy="LightGBM"), logreg], ignore_index=True)
        cand = cand[cand.val_trades >= ex.MIN_TRADES_SEL]
        best = cand.sort_values("val_tstat", ascending=False, kind="mergesort").iloc[0]
        rows.append({"seed": seed, "chosen": f"{best.strategy} {best.tf}/{best.horizon}", "candidates": len(cand),
                     **{k: best[k] for k in ("val_trades", "val_tstat", "test_trades", "test_net_per_trade")}})
    return pd.DataFrame(rows)


def main() -> None:
    raw = ex.load_raw()
    seeds = params.SEEDS["ensemble"]
    sweep, logreg = [], []
    for tf in ("M5", "M15", "H1"):
        for h in (6, 12, 24):
            print(f"  {tf} / horizon {h}", flush=True)
            with ex.settings(tf, h):
                df, data = ex.prepare(raw, tf)
                tr, va, te = ex.split3(data, h)
                models = []
                for seed in seeds:
                    models.append(fit_lgbm(tr, va, seed))
                    sweep.append({"tf": tf, "horizon": h, "seed": str(seed),
                                  "best_iteration": models[-1].best_iteration_, **evaluate(models[-1], df, va, te)})
                sweep.append({"tf": tf, "horizon": h, "seed": "ensemble", **evaluate(SeedEnsemble(models), df, va, te)})
                logreg.append({"tf": tf, "horizon": h, "strategy": "LogReg",
                               **evaluate(ex.fit_model("LogReg", tr, va), df, va, te)})
    sweep = pd.DataFrame(sweep)
    ex.RES_DIR.mkdir(exist_ok=True)
    sweep.to_csv(ex.RES_DIR / "seed_sweep.csv", index=False)
    summarise(sweep).to_csv(ex.RES_DIR / "seed_summary.csv", index=False)
    selection = select_per_seed(sweep, pd.DataFrame(logreg))
    selection.to_csv(ex.RES_DIR / "seed_selection.csv", index=False)
    write_manifest(ex.RES_DIR)
    print(selection.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
