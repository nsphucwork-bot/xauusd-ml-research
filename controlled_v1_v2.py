"""Controlled gap-filter experiment: v1 (every missing bar is a gap) against v2 (only breaks of 3 hours or more).

Usage: python controlled_v1_v2.py; writes results/controlled_v1_v2.csv.
Only GAP_MIN_HOURS changes. Bars, features, horizon, seeds and the val/test start times are shared; thresholds
are selected on each variant's own validation rows. Descriptive analysis of an already examined test period.
"""
import warnings
from contextlib import contextmanager

import pandas as pd

import experiments as ex
import params
from features import FEATURE_COLS
from signals import predict_probs

warnings.filterwarnings("ignore")

VARIANTS = {"v1_strict": 0.0, "v2_weekend": 3.0}
CONFIGS = (("H1", 12), ("M5", 12))
NEW_YORK = (13, 21)                       # UTC hours, as in features.session


@contextmanager
def gap_min_hours(value: float):
    """Temporarily set params.GAP_MIN_HOURS."""
    old = params.GAP_MIN_HOURS
    params.GAP_MIN_HOURS = value
    try:
        yield
    finally:
        params.GAP_MIN_HOURS = old


def split_at(data: pd.DataFrame, val_start, test_start, purge: int):
    """Split by shared start times, dropping the last purge rows before each boundary (as split3 does)."""
    train = data[data["time"] < val_start]
    val = data[(data["time"] >= val_start) & (data["time"] < test_start)]
    return train.iloc[:-purge], val.iloc[:-purge], data[data["time"] >= test_start]


def new_york_share(rows: pd.DataFrame) -> float:
    """Return the share of rows whose signal bar opens in the New York session."""
    return float(rows["time"].dt.hour.between(NEW_YORK[0], NEW_YORK[1] - 1).mean())


def evaluate(model, df, train, rows, thr, rmin, block, boot) -> dict:
    """Score one fitted model on one set of test rows."""
    P = predict_probs(model, rows[FEATURE_COLS])
    y = (rows["label"] + 1).astype(int).values
    auc_vol, auc_dir = ex.aucs(P, y)
    (vol_lo, vol_hi), (dir_lo, dir_hi) = ex.block_ci(P, y, block, boot)
    trades = ex.run_backtest(df, ex.frame(rows, ex.make_signal(P, rows, thr, rmin)), ex.DYNAMIC_COST)
    m = ex.summarize(trades)
    net_lo, net_hi = ex.block_mean_ci(trades["pnl"].values, 5, 10 * boot)
    return {"rows": len(rows), "ny_share": new_york_share(rows),
            "share_short": float((y == 0).mean()), "share_flat": float((y == 1).mean()),
            "share_long": float((y == 2).mean()),
            "auc_vol": auc_vol, "auc_vol_lo": vol_lo, "auc_vol_hi": vol_hi,
            "auc_vol_hour_lookup": ex.aucs(ex.hour_lookup_probs(train, rows), y)[0],
            "auc_dir": auc_dir, "auc_dir_lo": dir_lo, "auc_dir_hi": dir_hi,
            "trades": m["trades"], "gross_per_trade": m["gross_per_trade"],
            "net_per_trade": m["net_per_trade"], "net_lo": net_lo, "net_hi": net_hi}


def run_config(raw, tf: str, horizon: int, boot: int = 500) -> list:
    """Fit both variants of one configuration and score own and common test rows."""
    with ex.settings(tf, horizon):
        with gap_min_hours(VARIANTS["v2_weekend"]):
            _, reference = ex.prepare(raw, tf)
        _, ref_val, ref_test = ex.split3(reference, horizon)
        val_start, test_start = ref_val["time"].iloc[0], ref_test["time"].iloc[0]
        prepared = {}
        for variant, hours in VARIANTS.items():
            with gap_min_hours(hours):
                df, data = ex.prepare(raw, tf)
            prepared[variant] = (df, data, split_at(data, val_start, test_start, horizon))
        common = set.intersection(*(set(p[2][2]["time"]) for p in prepared.values()))

        out = []
        block = max(48, 4 * horizon)
        for name in ex.MODELS:
            for variant, (df, data, (tr, va, te)) in prepared.items():
                model = ex.fit_model(name, tr, va)
                P_val = predict_probs(model, va[FEATURE_COLS])
                thr, rmin, fallback = ex.select_params(P_val, va, df, ex.DYNAMIC_COST)
                val_trades = ex.run_backtest(df, ex.frame(va, ex.make_signal(P_val, va, thr, rmin)), ex.DYNAMIC_COST)
                head = {"tf": tf, "horizon": horizon, "strategy": name, "variant": variant,
                        "gap_min_hours": VARIANTS[variant], "val_start": str(val_start), "test_start": str(test_start),
                        "all_rows": len(data), "all_rows_ny_share": new_york_share(data),
                        "train_rows": len(tr), "val_rows": len(va), "thr": thr, "rmin": rmin, "fallback": fallback,
                        "val_trades": len(val_trades), "val_tstat": ex.tstat(val_trades["pnl"])}
                for eval_set, rows in (("own_test", te), ("common_test", te[te["time"].isin(common)])):
                    out.append({**head, "eval_set": eval_set,
                                **evaluate(model, df, tr, rows, thr, rmin, block, boot)})
    return out


def main() -> None:
    """Run both configurations and write the comparison table."""
    raw = ex.load_raw()
    rows = []
    for tf, horizon in CONFIGS:
        print(f"  {tf} / horizon {horizon}", flush=True)
        rows += run_config(raw, tf, horizon)
    table = pd.DataFrame(rows)
    ex.RES_DIR.mkdir(exist_ok=True)
    table.to_csv(ex.RES_DIR / "controlled_v1_v2.csv", index=False)
    show = ["tf", "strategy", "variant", "eval_set", "rows", "ny_share", "share_flat", "auc_vol",
            "auc_vol_hour_lookup", "auc_dir", "trades", "net_per_trade"]
    print(table[show].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
