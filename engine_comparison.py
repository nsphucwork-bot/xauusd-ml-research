"""Old (v2, Bid triggers with the spread subtracted) against new (Bid/Ask) execution on identical models.

Usage: python engine_comparison.py; writes results/engine_comparison.csv.
v2_*: selected and scored with the old engine. fixed_*: the same signals scored with the new engine.
new_*: selected and scored with the new engine.
"""
import warnings

import pandas as pd

import experiments as ex
from features import FEATURE_COLS
from signals import predict_probs

warnings.filterwarnings("ignore")


def score(df, ds, sig, bid_only, prefix):
    """Return trade count, net expectancy and t-statistic under one engine."""
    t = ex.run_backtest(df, ex.frame(ds, sig), ex.DYNAMIC_COST, bid_only=bid_only)
    return {f"{prefix}_trades": len(t), f"{prefix}_net": t["pnl"].mean() if len(t) else float("nan"),
            f"{prefix}_tstat": ex.tstat(t["pnl"]) if len(t) > 1 else float("nan")}


def compare(df, va, te, P) -> dict:
    """Select thresholds under each engine on validation and score both splits."""
    row = {}
    for engine, bid_only in (("v2", True), ("new", False)):
        thr, rmin, _ = ex.select_params(P["val"], va, df, ex.DYNAMIC_COST, bid_only=bid_only)
        row.update({f"{engine}_thr": thr, f"{engine}_rmin": rmin})
        for split, ds in (("val", va), ("test", te)):
            sig = ex.make_signal(P[split], ds, thr, rmin)
            row.update(score(df, ds, sig, bid_only, f"{engine}_{split}"))
            if bid_only:
                row.update(score(df, ds, sig, False, f"fixed_{split}"))
    return row


def main() -> None:
    raw = ex.load_raw()
    rows = []
    for tf in ("M5", "M15", "H1"):
        for h in (6, 12, 24):
            print(f"  {tf} / horizon {h}", flush=True)
            with ex.settings(tf, h):
                df, data = ex.prepare(raw, tf)
                tr, va, te = ex.split3(data, h)
                for name in ex.MODELS:
                    model = ex.fit_model(name, tr, va)
                    P = {s: predict_probs(model, d[FEATURE_COLS]) for s, d in (("val", va), ("test", te))}
                    rows.append({"tf": tf, "horizon": h, "strategy": name, **compare(df, va, te, P)})
    table = pd.DataFrame(rows)
    ex.RES_DIR.mkdir(exist_ok=True)
    table.to_csv(ex.RES_DIR / "engine_comparison.csv", index=False)
    for engine in ("v2", "new"):
        c = table[table[f"{engine}_val_trades"] >= ex.MIN_TRADES_SEL]
        b = c.sort_values(f"{engine}_val_tstat", ascending=False).iloc[0]
        print(f"{engine} engine selects {b.strategy} {b.tf}/{b.horizon}: validation t {b[f'{engine}_val_tstat']:.2f}, "
              f"test {b[f'{engine}_test_trades']} trades, net {b[f'{engine}_test_net']:.3f}")


if __name__ == "__main__":
    main()
