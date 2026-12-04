"""Single-split training pipeline that produces the model used by live.py and bot.py."""
import json
import warnings
from datetime import datetime
import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import params
from backtest import run_backtest, metrics
from clean import load_raw, clean
from signals import MODEL_DIR, predict_probs, probs_to_signal

warnings.filterwarnings("ignore", message=".*eval_set.*")

COST = params.SPREAD_PRICE + params.SLIPPAGE_ROUND_TRIP
SHOW = ["strategy", "split", "thr", "trades", "win_rate", "profit_factor",
        "avg_pnl", "total_net", "gross_total", "max_dd", "sharpe_d"]


def load_split(name: str, feats: list) -> pd.DataFrame:
    """Load one dataset split and drop rows with missing features."""
    path = config.DATA_DIR / f"dataset_{config.SYMBOL}_{config.TIMEFRAME}_{name}.parquet"
    ds = pd.read_parquet(path)
    ds[feats] = ds[feats].replace([np.inf, -np.inf], np.nan)
    return ds.dropna(subset=feats).reset_index(drop=True)


def evaluate(name, split, df_full, ds, sig, thr=None):
    """Return (metrics, net trades) at fixed cost."""
    sf = pd.DataFrame({"time": ds["time"], "signal": sig, "atr": ds["atr"]})
    net = run_backtest(df_full, sf, COST)
    gross = run_backtest(df_full, sf, 0.0)
    m = metrics(net)
    m.update(strategy=name, split=split, thr=thr,
             gross_total=gross["pnl"].sum() if len(gross) else 0.0)
    return m, net


def choose_threshold(P_val, ds_val, df_full, name):
    """Return the validation threshold with the highest total net PnL and enough trades."""
    best_thr, best_pnl = None, -np.inf
    for thr in params.THR_GRID:
        m, _ = evaluate(name, "val", df_full, ds_val, probs_to_signal(P_val, thr), thr)
        if m["trades"] >= params.MIN_TRADES_FOR_THR and m["total_net"] > best_pnl:
            best_thr, best_pnl = thr, m["total_net"]
    if best_thr is None:
        print(f"[{name}] no threshold reaches {params.MIN_TRADES_FOR_THR} validation trades; using 0.5")
        best_thr = 0.5
    return best_thr


def ema_cross_signal(ds):
    """Return +1/-1 on EMA10/EMA20 crossovers."""
    x = ds["ema10_20"]
    prev = x.shift(1)
    sig = np.zeros(len(ds), dtype=int)
    sig[((x > 0) & (prev <= 0)).values] = 1
    sig[((x < 0) & (prev >= 0)).values] = -1
    return sig


def make_lgbm(seed: int = params.SEEDS["model"], **kw):
    """LightGBM 3-class classifier with deterministic, single-threaded training."""
    return lgb.LGBMClassifier(objective="multiclass", n_estimators=1000, learning_rate=0.03,
                              num_leaves=15, min_child_samples=200, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, reg_lambda=5.0, importance_type="gain",
                              random_state=seed, deterministic=True, force_col_wise=True, n_jobs=1,
                              verbose=-1, **kw)


def main() -> None:
    """Train, select thresholds on validation, report, and save the LightGBM model."""
    meta_ds = json.loads((config.DATA_DIR / "dataset_meta.json").read_text(encoding="utf-8"))
    feats = meta_ds["features"]
    tr, va, te = (load_split(n, feats) for n in ("train", "val", "test"))
    ytr, yva, yte = ((d["label"] + 1).astype(int) for d in (tr, va, te))
    df_full = clean(load_raw())
    print(f"Train {len(tr)} | Val {len(va)} | Test {len(te)} rows | cost per trade = {COST:.2f} USD/oz")

    major = ytr.mode()[0]
    print(f"\n[Majority class] accuracy val={np.mean(yva == major):.3f} test={np.mean(yte == major):.3f}")

    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1))
    lr.fit(tr[feats], ytr)
    P_lr = {k: predict_probs(lr, d[feats]) for k, d in (("val", va), ("test", te))}
    print(f"[LogReg] accuracy val={accuracy_score(yva, lr.predict(va[feats])):.3f} "
          f"logloss val={log_loss(yva, P_lr['val'], labels=[0, 1, 2]):.4f}")

    print("\n[LightGBM] TimeSeriesSplit walk-forward on train:")
    for i, (a, b) in enumerate(TimeSeriesSplit(n_splits=4, gap=params.HORIZON_BARS).split(tr)):
        m = make_lgbm().set_params(n_estimators=200)
        m.fit(tr[feats].iloc[a], ytr.iloc[a])
        P = predict_probs(m, tr[feats].iloc[b])
        print(f"  fold {i + 1}: accuracy={accuracy_score(ytr.iloc[b], P.argmax(1)):.3f} "
              f"logloss={log_loss(ytr.iloc[b], P, labels=[0, 1, 2]):.4f}")

    gbm = make_lgbm()
    gbm.fit(tr[feats], ytr, eval_set=[(va[feats], yva)],
            callbacks=[lgb.early_stopping(50, verbose=False)])
    P_gb = {k: predict_probs(gbm, d[feats]) for k, d in (("val", va), ("test", te))}
    print(f"[LightGBM] best_iteration={gbm.best_iteration_} | accuracy val={accuracy_score(yva, P_gb['val'].argmax(1)):.3f} "
          f"test={accuracy_score(yte, P_gb['test'].argmax(1)):.3f} | logloss val={log_loss(yva, P_gb['val'], labels=[0, 1, 2]):.4f}")
    print("Top 8 features:\n", pd.Series(gbm.feature_importances_, index=feats).sort_values(ascending=False).head(8).round(1).to_string())

    # thresholds come from validation only
    thr_lr = choose_threshold(P_lr["val"], va, df_full, "LogReg")
    thr_gb = choose_threshold(P_gb["val"], va, df_full, "LightGBM")

    rows, test_trades = [], {}
    for split, ds in (("val", va), ("test", te)):
        strategies = [("EMA cross", ema_cross_signal(ds), None),
                      ("LogReg", probs_to_signal(P_lr[split], thr_lr), thr_lr),
                      ("LightGBM", probs_to_signal(P_gb[split], thr_gb), thr_gb)]
        for name, sig, thr in strategies:
            m, net = evaluate(name, split, df_full, ds, sig, thr)
            rows.append(m)
            if split == "test":
                test_trades[name] = net
    report = pd.DataFrame(rows)[SHOW]
    print("\n===== BACKTEST REPORT (USD/oz, net of costs; gross = before costs) =====")
    print(report.round(3).to_string(index=False))

    plt.figure(figsize=(10, 4))
    for name, tdf in test_trades.items():
        if len(tdf):
            plt.plot(tdf["exit_time"], tdf["pnl"].cumsum(), label=f"{name} ({len(tdf)} trades)")
    plt.axhline(0, color="gray", lw=0.8)
    plt.title("TEST equity (net of costs)")
    plt.legend()
    plt.tight_layout()
    MODEL_DIR.mkdir(exist_ok=True)
    plt.savefig(MODEL_DIR / "equity_test.png", dpi=120)
    report.to_csv(MODEL_DIR / "backtest_report.csv", index=False)

    joblib.dump(gbm, MODEL_DIR / "lgbm_model.joblib")
    meta = {"symbol": config.SYMBOL, "timeframe": config.TIMEFRAME, "features": feats, "thr": thr_gb,
            "horizon_bars": params.HORIZON_BARS, "sl_atr": params.SL_ATR, "tp_atr": params.TP_ATR,
            "cost": COST, "atr_k": params.ATR_K, "best_iteration": int(gbm.best_iteration_),
            "trained_at": datetime.now().isoformat(timespec="seconds")}
    (MODEL_DIR / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {MODEL_DIR} (lgbm_model.joblib, model_meta.json, equity_test.png, backtest_report.csv)")

    t = report[report["split"] == "test"].set_index("strategy")
    gb_n, gb_net = int(t.loc["LightGBM", "trades"]), t.loc["LightGBM", "total_net"]
    base_best = t.loc[["EMA cross", "LogReg"], "total_net"].max()
    print("\n===== AUTOMATIC NOTE =====")
    if gb_n == 0:
        print("LightGBM gives no test signal at the selected threshold: no evidence of an edge.")
    elif gb_net > 0 and gb_net > base_best:
        print(f"LightGBM is net positive on test ({gb_net:.2f} USD/oz) and above the best baseline ({base_best:.2f}). "
              "This still needs confirmation on new data.")
    else:
        print(f"LightGBM shows no net edge on test ({gb_net:.2f} vs best baseline {base_best:.2f} USD/oz).")



if __name__ == "__main__":
    main()
