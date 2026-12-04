"""Exploratory analysis run after the main grid (never used for selection): AUC source and session coverage.

Usage: python extra_analysis.py [--horizons 6,12,24]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiments as ex
from ensemble import fit_ensemble
from features import FEATURE_COLS
from signals import predict_probs

TIME_COLS = ["hour_sin", "hour_cos", "dow", "session"]
VARIANTS = {"all_features": FEATURE_COLS,
            "time_only": TIME_COLS,
            "no_time_features": [c for c in FEATURE_COLS if c not in TIME_COLS]}
ALL_NAMES = list(VARIANTS) + ["hour_lookup"]
PLOT_LABELS = {
    "all_features": "All features",
    "time_only": "Hour-of-day only",
    "no_time_features": "No hour-of-day",
    "hour_lookup": "HourLookup",
}
COLORS = ["#1f4e79", "#e9c46a", "#2a9d8f", "#9e9e9e"]


def main():
    """Write the AUC ablation table, session coverage and figure 8."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tfs", default="M5,M15,H1")
    ap.add_argument("--horizons", default="6,12")
    ap.add_argument("--boot", type=int, default=500)
    args = ap.parse_args()
    tfs, horizons = args.tfs.split(","), [int(x) for x in args.horizons.split(",")]

    raw = ex.load_raw()
    ex.resample_report(raw, tfs)
    rows, cover = [], []
    for tf in tfs:
        for h in horizons:
            print(f"  running {tf} / horizon {h} ...", flush=True)
            with ex.settings(tf, h):
                df, data = ex.prepare(raw, tf)
                tr, va, te = ex.split3(data, h)
                yte = (te["label"] + 1).astype(int).values
                # session coverage of labelled rows
                sess = np.select([data["time"].dt.hour < 7, data["time"].dt.hour < 13, data["time"].dt.hour < 21], [0, 1, 2], 3)
                share = pd.Series(sess).value_counts(normalize=True).reindex([0, 1, 2, 3]).fillna(0)
                cover.append({"tf": tf, "horizon": h, "rows": len(data), **{ex.SESSION_NAMES[i]: round(share[i], 3) for i in range(4)}})
                block = max(48, 4 * h)
                preds = {}
                for name, cols in VARIANTS.items():
                    m = fit_ensemble(tr, va, cols)
                    preds[name] = predict_probs(m, te[cols])
                preds["hour_lookup"] = ex.hour_lookup_probs(tr, te)
                for name, P in preds.items():
                    av, ad = ex.aucs(P, yte)
                    (vl, vh), (dl, dh) = ex.block_ci(P, yte, block, args.boot)
                    rows.append({"tf": tf, "horizon": h, "variant": name, "n_test": len(te),
                                 "auc_vol": av, "auc_vol_lo": vl, "auc_vol_hi": vh,
                                 "auc_dir": ad, "auc_dir_lo": dl, "auc_dir_hi": dh})
    res = pd.DataFrame(rows)
    cov = pd.DataFrame(cover)
    ex.RES_DIR.mkdir(exist_ok=True)
    res.to_csv(ex.RES_DIR / "extra_auc_ablation.csv", index=False)
    cov.to_csv(ex.RES_DIR / "extra_coverage.csv", index=False)

    print("\n===== TEST AUC (95% block-bootstrap CI) =====")
    show = res.copy()
    show["auc_vol"] = show.apply(lambda r: f"{r.auc_vol:.3f} [{r.auc_vol_lo:.3f}, {r.auc_vol_hi:.3f}]", axis=1)
    show["auc_dir"] = show.apply(lambda r: f"{r.auc_dir:.3f} [{r.auc_dir_lo:.3f}, {r.auc_dir_hi:.3f}]", axis=1)
    print(show[["tf", "horizon", "variant", "n_test", "auc_vol", "auc_dir"]].to_string(index=False))
    print("\n===== SHARE OF LABELLED ROWS BY SESSION (UTC) =====")
    print(cov.to_string(index=False))

    cfgs = [f"{a}/{b}" for a, b in dict.fromkeys(zip(res["tf"], res["horizon"]))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    for ax, key, title in ((axes[0], "auc_vol", "Flat vs. Active Bar Detection (Volatility)"),
                           (axes[1], "auc_dir", "Directional Prediction (Up vs. Down)")):
        for i, (variant, col) in enumerate(zip(ALL_NAMES, COLORS)):
            d = res[res.variant == variant]
            y = d[key].values
            err = np.vstack([y - d[key + "_lo"].values, d[key + "_hi"].values - y])
            ax.bar(np.arange(len(d)) + (i - 1.5) * 0.2, y, 0.2, yerr=err, capsize=2,
                   label=PLOT_LABELS[variant], color=col)
        ax.axhline(0.5, color="gray", ls="--")
        ax.set_xticks(np.arange(len(cfgs)))
        ax.set_xticklabels(cfgs)
        ax.set_ylim(0.4, 0.7)
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    fig.suptitle("Source of Predictability: Time-of-Day vs. Realized Volatility (Test AUC, Block-Bootstrap CI)")
    fig.tight_layout()
    fig.savefig(ex.RES_DIR / "fig8_ablation.png", dpi=130)
    plt.close(fig)
    print(f"\nSaved extra_auc_ablation.csv, extra_coverage.csv, fig8_ablation.png to {ex.RES_DIR}")


if __name__ == "__main__":
    main()