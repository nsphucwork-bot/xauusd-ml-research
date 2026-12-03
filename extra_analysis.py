"""Phân tích bổ sung (EXPLORATORY, chạy SAU thí nghiệm chính, không dùng để chọn lại cấu hình).
  A. Khoảng tin cậy block-bootstrap cho AUC (nhãn chồng lấn nhau nên bootstrap từng hàng quá hẹp).
  B. Tách nguồn dự báo biến động: toàn bộ feature / chỉ giờ-ngày / không có giờ-ngày / bảng tra theo giờ (baseline).
  C. Độ phủ theo phiên của dữ liệu có nhãn: kiểm tra thiên lệch do nghỉ phiên hàng ngày.
Chạy:  python extra_analysis.py            (mặc định các cấu hình 6 và 12 nến, giống lần chạy chính)"""
import argparse

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import experiments as ex
from features import FEATURE_COLS
from signals import predict_probs
from train import make_lgbm

TIME_COLS = ["hour_sin", "hour_cos", "dow", "session"]
VARIANTS = {"toan_bo_feature": FEATURE_COLS,
            "chi_gio_ngay": TIME_COLS,
            "khong_gio_ngay": [c for c in FEATURE_COLS if c not in TIME_COLS]}
ALL_NAMES = list(VARIANTS) + ["bang_tra_gio"]
PLOT_LABELS = {
    "toan_bo_feature": "All features",
    "chi_gio_ngay": "Hour-of-day only",
    "khong_gio_ngay": "No hour-of-day",
    "bang_tra_gio": "HourLookup",
}
COLORS = ["#1f4e79", "#e9c46a", "#2a9d8f", "#9e9e9e"]


def main():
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
            print(f"  đang chạy {tf} / chân trời {h} ...", flush=True)
            with ex.settings(tf, h):
                df, data = ex.prepare(raw, tf)
                tr, va, te = ex.split3(data, h)
                ytr, yva, yte = [(d["label"] + 1).astype(int).values for d in (tr, va, te)]
                # C. độ phủ theo phiên của các hàng có nhãn hợp lệ
                sess = np.select([data["time"].dt.hour < 7, data["time"].dt.hour < 13, data["time"].dt.hour < 21], [0, 1, 2], 3)
                share = pd.Series(sess).value_counts(normalize=True).reindex([0, 1, 2, 3]).fillna(0)
                cover.append({"tf": tf, "horizon": h, "rows": len(data), **{ex.SESSION_NAMES[i]: round(share[i], 3) for i in range(4)}})
                block = max(48, 4 * h)
                preds = {}
                for name, cols in VARIANTS.items():
                    m = make_lgbm()
                    m.fit(tr[cols], ytr, eval_set=[(va[cols], yva)], callbacks=[lgb.early_stopping(50, verbose=False)])
                    preds[name] = predict_probs(m, te[cols])
                preds["bang_tra_gio"] = ex.hour_lookup_probs(tr, te)          # baseline: chỉ bảng tra theo giờ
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

    print("\n===== A+B. AUC trên tập test (khoảng tin cậy 95% block-bootstrap) =====")
    show = res.copy()
    show["auc_vol"] = show.apply(lambda r: f"{r.auc_vol:.3f} [{r.auc_vol_lo:.3f}, {r.auc_vol_hi:.3f}]", axis=1)
    show["auc_dir"] = show.apply(lambda r: f"{r.auc_dir:.3f} [{r.auc_dir_lo:.3f}, {r.auc_dir_hi:.3f}]", axis=1)
    print(show[["tf", "horizon", "variant", "n_test", "auc_vol", "auc_dir"]].to_string(index=False))
    print("\n===== C. Tỷ lệ hàng có nhãn theo phiên (UTC) =====")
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
    print(f"\nĐã lưu extra_auc_ablation.csv, extra_coverage.csv, fig8_ablation.png vào {ex.RES_DIR}")


if __name__ == "__main__":
    main()