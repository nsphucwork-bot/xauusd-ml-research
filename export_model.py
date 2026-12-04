"""Export one configuration for live.py / bot.py, to verify that live signals match the backtest.

Usage: python export_model.py [--tf M15 --horizon 12 --model LightGBM] [--allow-mismatch]
Fits on the research split, checks the result against results/experiment_table.csv and replays the
live pipeline on test bars. Nothing is saved if a check fails.
"""
import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd

import config
import experiments as ex
import params
from clean import STEP_MIN
from features import FEATURE_COLS
from manifest import run_manifest
from signals import BOT_META, BOT_MODEL, MODEL_DIR, latest_signal, m5_bars_needed, predict_probs

warnings.filterwarnings("ignore")


def replay(model, meta, raw, data, test, n_even=200):
    """Run the live pipeline on test bars (all signal bars plus an even sample) and compare with research."""
    P = predict_probs(model, test[FEATURE_COLS])
    sig = ex.make_signal(P, test, meta["thr"], meta["rmin"])
    rows = np.union1d(np.flatnonzero(sig != 0), np.linspace(0, len(test) - 1, n_even).astype(int))
    offset = pd.Timedelta(hours=params.SERVER_UTC_OFFSET_HOURS)
    step = pd.Timedelta(minutes=STEP_MIN[meta["timeframe"]])
    agree, gap, n = 0, 0.0, 0
    for i in rows:
        t = test["time"].iloc[i]
        forming = raw["time"].searchsorted(t + offset + step)       # first M5 bar after the signal bar
        if forming >= len(raw):
            continue
        window = raw.iloc[max(0, forming + 1 - m5_bars_needed(meta["timeframe"])): forming + 1]
        live = latest_signal(model, meta, window)
        if live["bar_time_utc"] != t:
            raise RuntimeError(f"Replay built bar {live['bar_time_utc']} instead of {t}")
        agree += live["signal"] == sig[i]
        gap = max(gap, abs(live["p_long"] - P[i, 2]), abs(live["p_short"] - P[i, 0]))
        n += 1
    return {"bars": n, "signal_bars": int((sig != 0).sum()), "signal_agreement": float(agree / n),
            "max_probability_gap": float(gap)}


def main() -> None:
    """Fit, verify and save the model bundle."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="M15")
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--model", default="LightGBM", choices=ex.MODELS)
    ap.add_argument("--allow-mismatch", action="store_true",
                    help="save even if the refit differs from the committed results (e.g. another platform)")
    args = ap.parse_args()

    manifest = run_manifest()
    raw = ex.load_raw()
    table = pd.read_csv(ex.RES_DIR / "experiment_table.csv")
    ref = table[(table.tf == args.tf) & (table.horizon == args.horizon) & (table.strategy == args.model)
                & (table.split == "test")].iloc[0]
    chosen = json.loads((ex.RES_DIR / "chosen.json").read_text(encoding="utf-8"))
    selected = (chosen["tf"], chosen["horizon"], chosen["strategy"]) == (args.tf, args.horizon, args.model)
    recorded = json.loads((ex.RES_DIR / "manifest.json").read_text(encoding="utf-8"))
    if recorded["data_sha256"] != manifest["data_sha256"]:
        raise SystemExit("The data file differs from the one behind results/. Rerun experiments.py first.")

    with ex.settings(args.tf, args.horizon) as k:
        df, data = ex.prepare(raw, args.tf)
        tr, va, te = ex.split3(data, args.horizon)
        model = ex.fit_model(args.model, tr, va)
        thr, rmin, _ = ex.select_params(predict_probs(model, va[FEATURE_COLS]), va, df, ex.DYNAMIC_COST)
        sig = ex.make_signal(predict_probs(model, te[FEATURE_COLS]), te, thr, rmin)
        trades = ex.run_backtest(df, ex.frame(te, sig), ex.DYNAMIC_COST)
        net = float(trades["pnl"].mean()) if len(trades) else float("nan")
        matches = bool(np.isclose(thr, ref["thr"]) and np.isclose(rmin, ref["rmin"]) and len(trades) == ref["trades"]
                       and np.isclose(net, ref["net_per_trade"], atol=1e-6, equal_nan=True))
        print(f"Refit: thr={thr} rmin={rmin} test trades={len(trades)} net/trade={net:.4f} | "
              f"matches results/: {matches}")
        if not matches and not args.allow_mismatch:
            raise SystemExit(f"Expected thr={ref['thr']} rmin={ref['rmin']} trades={ref['trades']:.0f} "
                             f"net/trade={ref['net_per_trade']:.4f}. Nothing saved (see --allow-mismatch).")

        note = (f"CONSISTENCY VERIFICATION ONLY: {len(trades)} test trades are not statistical evidence of an edge.")
        if not selected:
            note += (f" {args.model} {args.tf}/{args.horizon} is not the configuration selected on validation "
                     f"({chosen['strategy']} {chosen['tf']}/{chosen['horizon']}).")
        meta = {"symbol": config.SYMBOL, "model": args.model, "timeframe": args.tf, "horizon_bars": args.horizon,
                "atr_k": k, "sl_atr": params.SL_ATR, "tp_atr": params.TP_ATR, "thr": float(thr), "rmin": float(rmin),
                "features": FEATURE_COLS, "n_models": len(getattr(model, "models", [model])),
                "selected_on_validation": selected, "test_trades": len(trades), "test_net_per_trade": net,
                "matches_results": matches, "note": note}
        meta["replay"] = replay(model, meta, raw, data, te)
        print(f"Live-pipeline replay: {meta['replay']}")
        if meta["replay"]["signal_agreement"] < 1.0 or meta["replay"]["max_probability_gap"] > 1e-6:
            raise SystemExit("The live pipeline does not reproduce the research signals. Nothing saved.")

    meta.update({key: manifest[key] for key in ("data_sha256", "python", "platform", "packages")})
    meta["seeds"] = params.SEEDS["ensemble"] if args.model == "LightGBM" else None
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / BOT_MODEL)
    (MODEL_DIR / BOT_META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {BOT_MODEL} and {BOT_META} to {MODEL_DIR}\n{note}")


if __name__ == "__main__":
    main()
