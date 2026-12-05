"""Grid of timeframes x horizons: select on validation, report on test.

Usage: python experiments.py [--quick]
"""
import argparse
import contextlib
import io
import json
import math
import warnings
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
import params
from backtest import metrics, run_backtest
from clean import EXPECTED_BARS, RULE, clean, load_raw, resample
from ensemble import fit_ensemble
from features import FEATURE_COLS, build_features
from labels import make_labels
from manifest import write_manifest
from signals import make_signal, predict_probs

warnings.filterwarnings("ignore")

RES_DIR = config.BASE_DIR / "results"
RMIN_GRID = [0.0, 3.0, 5.0, 8.0]               # trade only if SL/TP distance >= rmin x current cost
COST_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
MIN_TRADES_SEL = 20                            # minimum validation trades for a candidate
DYNAMIC_COST = None                            # run_backtest: per-bar spread plus slippage
SESSION_NAMES = {0: "Asia (00-07 UTC)", 1: "London (07-13 UTC)",
                 2: "New York (13-21 UTC)", 3: "Late (21-24 UTC)"}   # fixed UTC hours; ignores DST
MODELS = ["LogReg", "LightGBM"]


def typical_cost(raw: pd.DataFrame) -> float:
    """Return median spread plus slippage in USD/oz (reference line for figures)."""
    return float(raw["spread"].median() * params.POINT + params.SLIPPAGE_ROUND_TRIP)


@contextmanager
def settings(tf: str, horizon: int):
    """Temporarily set timeframe and horizon; label threshold, SL and TP scale as sqrt(horizon/12) x ATR."""
    old = (config.TIMEFRAME, params.HORIZON_BARS, params.ATR_K, params.SL_ATR, params.TP_ATR)
    k = math.sqrt(horizon / 12)
    config.TIMEFRAME, params.HORIZON_BARS, params.ATR_K, params.SL_ATR, params.TP_ATR = tf, horizon, k, k, k
    try:
        yield k
    finally:
        config.TIMEFRAME, params.HORIZON_BARS, params.ATR_K, params.SL_ATR, params.TP_ATR = old


def resample_report(raw: pd.DataFrame, tfs) -> None:
    """Print how many resampled bars are dropped as incomplete."""
    for tf in tfs:
        if tf == "M5":
            continue
        cnt = raw.set_index("time").resample(RULE[tf], label="left", closed="left")["open"].count()
        cnt = cnt[cnt > 0]
        bad = int((cnt != EXPECTED_BARS[tf]).sum())
        print(f"bar_count check {tf}: {len(cnt)} resampled bars, {bad} incomplete dropped ({bad / max(len(cnt), 1):.2%})")


def prepare(raw: pd.DataFrame, tf: str, require_label: bool = True):
    """Inside settings(): return (cleaned bars, dataset with features and labels).

    require_label=False keeps every row with valid features, including rows whose label window crosses a break or runs past
    the end of the data. Training and AUCs need labels; trading rows (v2.2 evaluation and the live path) must not.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        df = clean(resample(raw, tf))
    feats = build_features(df)
    lab = make_labels(df, feats["atr"])
    base = [c for c in ["time", "open", "high", "low", "close", "tick_volume", "spread"] if c in df.columns]
    data = pd.concat([df[base], feats, lab, df[["gap_before"]]], axis=1)
    data[FEATURE_COLS] = data[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=FEATURE_COLS + (["label"] if require_label else []) + ["atr"]).reset_index(drop=True)
    return df, data


def split3(data: pd.DataFrame, purge: int):
    n = len(data)
    i1 = int(n * params.TRAIN_FRAC)
    i2 = int(n * (params.TRAIN_FRAC + params.VAL_FRAC))
    return data.iloc[: i1 - purge], data.iloc[i1: i2 - purge], data.iloc[i2:]


def tstat(x) -> float:
    """Return the one-sample t-statistic of x (-inf if undefined)."""
    x = np.asarray(x, float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return -np.inf
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def frame(ds: pd.DataFrame, sig: np.ndarray) -> pd.DataFrame:
    """Return the signal frame expected by run_backtest."""
    return pd.DataFrame({"time": ds["time"].values, "signal": sig, "atr": ds["atr"].values})


def summarize(trades: pd.DataFrame) -> dict:
    """Return trade metrics including gross and net expectancy and the t-statistic."""
    m = metrics(trades)
    n = m["trades"]
    m["gross_per_trade"] = (trades["pnl"] + trades["cost"]).mean() if n else np.nan
    m["mean_cost"] = trades["cost"].mean() if n else np.nan
    m["net_per_trade"] = m["avg_pnl"]
    m["tstat"] = tstat(trades["pnl"]) if n else -np.inf
    return m


def select_params(P_val, va, df, cost, bid_only=False):
    """Pick (thr, rmin) by validation t-statistic; the third value flags the fallback (too few trades)."""
    best, fb = None, None
    for thr in params.THR_GRID:
        for rmin in RMIN_GRID:
            t = run_backtest(df, frame(va, make_signal(P_val, va, thr, rmin)), cost, bid_only=bid_only)
            n = len(t)
            if fb is None or n > fb[0]:
                fb = (n, thr, rmin)
            if n >= MIN_TRADES_SEL:
                ts = tstat(t["pnl"])
                if best is None or ts > best[0]:
                    best = (ts, thr, rmin)
    return (best[1], best[2], False) if best else (fb[1], fb[2], True)


def aucs(P: np.ndarray, y: np.ndarray):
    """Return (flat-vs-active AUC, up-vs-down AUC among non-flat rows)."""
    flat = (y == 1).astype(int)
    auc_vol = roc_auc_score(flat, P[:, 1]) if 0 < flat.sum() < len(flat) else np.nan
    nz = y != 1
    yd = (y[nz] == 2).astype(int)
    auc_dir = roc_auc_score(yd, P[nz, 2] / (P[nz, 2] + P[nz, 0] + 1e-12)) if 0 < yd.sum() < len(yd) else np.nan
    return auc_vol, auc_dir


def fit_model(name: str, tr, va):
    """LogReg, or the seed-averaged LightGBM ensemble."""
    if name == "LogReg":
        y = (tr["label"] + 1).astype(int)
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1)).fit(tr[FEATURE_COLS], y)
    return fit_ensemble(tr, va)


def ema_cross_signal(ds):
    """Return +1/-1 on EMA10/EMA20 crossovers."""
    x = ds["ema10_20"]
    prev = x.shift(1)
    sig = np.zeros(len(ds), dtype=int)
    sig[((x > 0) & (prev <= 0)).values] = 1
    sig[((x < 0) & (prev >= 0)).values] = -1
    return sig


def hour_lookup_probs(tr: pd.DataFrame, ds: pd.DataFrame, alpha: float = 1.0) -> np.ndarray:
    """Return P(class | UTC hour) counted on train with Laplace smoothing; columns are [-1, 0, +1]."""
    y = (tr["label"] + 1).astype(int).values
    h_tr = tr["time"].dt.hour.values
    counts = np.full((24, 3), alpha)
    for k in (0, 1, 2):
        np.add.at(counts[:, k], h_tr[y == k], 1)
    P = counts / counts.sum(axis=1, keepdims=True)
    return P[ds["time"].dt.hour.values]


def block_ci(P, y, block, n_boot, seed=params.SEEDS["auc_boot"]):
    """Return circular block-bootstrap 95% CIs for volatility and direction AUC (rows overlap)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    nb = int(np.ceil(n / block))
    v, d = [], []
    for _ in range(n_boot):
        starts = rng.integers(0, n, nb)
        idx = ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]
        a, b = aucs(P[idx], y[idx])
        v.append(a)
        d.append(b)
    q = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))
    return q(v), q(d)


def block_mean_ci(x, block, n_boot, seed=params.SEEDS["trade_boot"]):
    """Return the circular block-bootstrap 95% CI for mean PnL per trade."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float("nan"), float("nan")
    block = min(block, n)
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, nb))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def sensitivity_min_trades(table: pd.DataFrame, thresholds=(20, 50, 100)) -> pd.DataFrame:
    """Re-select the configuration on validation under several minimum trade counts."""
    v = table[(table.split == "val") & table.strategy.isin(MODELS)]
    te = table[table.split == "test"].set_index(["tf", "horizon", "strategy"])
    rows = []
    for m in thresholds:
        c = v[v.trades >= m]
        if c.empty:
            rows.append(dict(min_trades=m, n_candidates=0))
            continue
        b = c.sort_values("tstat", ascending=False).iloc[0]
        t = te.loc[(b["tf"], int(b["horizon"]), b["strategy"])]
        rows.append(dict(min_trades=m, n_candidates=len(c), chosen=f"{b['strategy']} {b['tf']}/{int(b['horizon'])}",
                         val_trades=int(b["trades"]), val_tstat=b["tstat"], test_trades=int(t["trades"]),
                         test_gross=t["gross_per_trade"], test_net=t["net_per_trade"], test_tstat=t["tstat"]))
    return pd.DataFrame(rows)


def process_config(raw, tf, h, ci_boot):
    """Return result rows and fitted models for one timeframe and horizon."""
    rows, store = [], {}
    with settings(tf, h) as k:
        cost = DYNAMIC_COST
        df, data = prepare(raw, tf)
        tr, va, te = split3(data, h)
        flat_pct = float((data["label"] == 0).mean())
        ys = {s: (d["label"] + 1).astype(int).values for s, d in (("val", va), ("test", te))}
        common = dict(tf=tf, horizon=h, atr_k=round(k, 3), n_rows=len(data), flat_pct=round(flat_pct, 3))
        block = max(48, 4 * h)

        def add_row(name, s, P, t, thr, rmin, fb):
            row = {**common, "strategy": name, "split": s, "thr": thr, "rmin": rmin, "fallback": fb}
            if t is not None:
                row.update(summarize(t))
                extra = params.SLIPPAGE_SENSITIVITY - params.SLIPPAGE_ROUND_TRIP   # slippage never moves a trade path
                row["net_per_trade_high_slip"] = row["net_per_trade"] - extra
                if s == "test" and len(t) >= 2:
                    row["gross_lo"], row["gross_hi"] = block_mean_ci((t["pnl"] + t["cost"]).values, 5, ci_boot)
                    row["net_lo"], row["net_hi"] = block_mean_ci(t["pnl"].values, 5, ci_boot)
            if P is not None:
                av, ad = aucs(P, ys[s])
                row.update(acc=accuracy_score(ys[s], P.argmax(1)), logloss=log_loss(ys[s], P, labels=[0, 1, 2]),
                           auc_vol=av, auc_dir=ad)
                if s == "test":
                    (row["auc_vol_lo"], row["auc_vol_hi"]), (row["auc_dir_lo"], row["auc_dir_hi"]) = block_ci(P, ys[s], block, ci_boot)
            rows.append(row)

        for name in MODELS:
            m = fit_model(name, tr, va)
            P = {s: predict_probs(m, d[FEATURE_COLS]) for s, d in (("val", va), ("test", te))}
            thr, rmin, fb = select_params(P["val"], va, df, cost)
            for s, d in (("val", va), ("test", te)):
                t = run_backtest(df, frame(d, make_signal(P[s], d, thr, rmin)), cost)
                add_row(name, s, P[s], t, thr, rmin, fb)
            store[(tf, h, name)] = dict(model=m, P_val=P["val"], P_test=P["test"], thr=thr, rmin=rmin)

        for s, d in (("val", va), ("test", te)):                       # forecast baseline
            add_row("HourLookup", s, hour_lookup_probs(tr, d), None, np.nan, np.nan, False)

        for s, d in (("val", va), ("test", te)):                       # strategy baseline
            t = run_backtest(df, frame(d, ema_cross_signal(d)), cost)
            add_row("EMA cross", s, None, t, np.nan, 0.0, False)
    return rows, store


def perm_test(df, te, sig, n_perm, seed=params.SEEDS["perm"], cost=0.0, **engine):
    """Return (observed PnL/trade, null draws, p): same signal times, random directions.

    cost=0.0 (default) is the v2.1 gross test. cost=DYNAMIC_COST re-simulates every draw with the Bid/Ask engine, the per-bar
    spread and slippage, so observed and null are net; engine passes causal=True and lookback to run_backtest.
    """
    rng = np.random.default_rng(seed)
    obs_trades = run_backtest(df, frame(te, sig), cost, **engine)
    obs = obs_trades["pnl"].mean()
    idx = np.flatnonzero(sig != 0)
    null = []
    for _ in range(n_perm):
        s = np.zeros_like(sig)
        s[idx] = rng.choice([-1, 1], size=len(idx))
        t = run_backtest(df, frame(te, s), cost, **engine)
        if len(t):
            null.append(t["pnl"].mean())
    null = np.array(null)
    p = (1 + (null >= obs).sum()) / (1 + len(null))
    return float(obs), null, float(p)


def walk_forward(data, df, name, cost, n_folds, start_frac=0.5):
    """Refit, re-select and trade over expanding windows; labels are purged by one horizon.

    start_frac = 0.5 is the v2.1 layout, whose folds 3 and 4 overlap the validation window of the main split.
    Use walk_forward_oos for folds inside the test window only.
    """
    n, purge = len(data), params.HORIZON_BARS
    edges = np.linspace(int(n * start_frac), n, n_folds + 1).astype(int)
    out, all_tr = [], []
    for k in range(n_folds):
        a, b = edges[k], edges[k + 1]
        fit_end = a - purge
        cut = int(fit_end * 0.8)
        tr, va, te = data.iloc[: cut - purge], data.iloc[cut:fit_end], data.iloc[a:b]
        m = fit_model(name, tr, va)
        thr, rmin, _ = select_params(predict_probs(m, va[FEATURE_COLS]), va, df, cost)
        t = run_backtest(df, frame(te, make_signal(predict_probs(m, te[FEATURE_COLS]), te, thr, rmin)), cost)
        all_tr.append(t)
        out.append(dict(fold=k + 1, start=str(te["time"].iloc[0])[:10], end=str(te["time"].iloc[-1])[:10], thr=thr,
                        rmin=rmin, trades=len(t), net_total=float(t["pnl"].sum()),
                        net_per_trade=float(t["pnl"].mean()) if len(t) else np.nan,
                        gross_per_trade=float((t["pnl"] + t["cost"]).mean()) if len(t) else np.nan))
    return pd.DataFrame(out), pd.concat(all_tr, ignore_index=True)


def walk_forward_oos(data, df, name, cost, n_folds):
    """Walk-forward whose folds lie inside the test window of the main split, so none overlaps its validation window."""
    return walk_forward(data, df, name, cost, n_folds, start_frac=params.TRAIN_FRAC + params.VAL_FRAC)


def fold_overlap(data, n_folds, start_frac, purge):
    """Share (%) of each walk-forward fold's rows that lie inside the validation window of split3(data, purge)."""
    n = len(data)
    i1, i2 = int(n * params.TRAIN_FRAC), int(n * (params.TRAIN_FRAC + params.VAL_FRAC)) - purge
    edges = np.linspace(int(n * start_frac), n, n_folds + 1).astype(int)
    return [100.0 * max(0, min(b, i2) - max(a, i1)) / (b - a) for a, b in zip(edges[:-1], edges[1:])]


def fig_timeframes(table, ref_cost):
    """Save gross PnL per trade by configuration."""
    d = table[(table.strategy == "LightGBM")].copy()
    d["cfg"] = d["tf"] + "/" + d["horizon"].astype(str)
    cfgs = list(dict.fromkeys(d["cfg"]))
    x = np.arange(len(cfgs))
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, (s, col) in enumerate((("val", "#7aa6c2"), ("test", "#1f4e79"))):
        v = [d[(d.cfg == c) & (d.split == s)]["gross_per_trade"].iloc[0] for c in cfgs]
        ax.bar(x + (i - 0.5) * 0.38, v, 0.38, label=s, color=col)
    ax.axhline(ref_cost, color="red", ls="--", label=f"typical cost/trade = {ref_cost:.2f}")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cfgs)
    ax.set_xlabel("timeframe / horizon (bars)")
    ax.set_ylabel("USD/oz")
    ax.set_title("LightGBM: Mean Gross PnL per Trade (Before Costs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RES_DIR / "fig1_timeframes.png", dpi=130)
    plt.close(fig)


def fig_auc(table):
    """Save test AUCs against the HourLookup baseline."""
    d = table[(table.strategy == "LightGBM") & (table.split == "test")].copy()
    k = table[(table.strategy == "HourLookup") & (table.split == "test")].set_index(["tf", "horizon"])
    d["cfg"] = d["tf"] + "/" + d["horizon"].astype(str)
    d["lookup_vol"] = [k.loc[(a, b), "auc_vol"] for a, b in zip(d["tf"], d["horizon"])]
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(x - 0.27, d["auc_vol"], 0.27, label="LightGBM: flat vs. active bar (volatility)", color="#2a9d8f")
    ax.bar(x, d["lookup_vol"], 0.27, label="HourLookup: volatility", color="#b7d9d3")
    ax.bar(x + 0.27, d["auc_dir"], 0.27, label="LightGBM: direction (up vs. down)", color="#e76f51")
    ax.axhline(0.5, color="gray", ls="--", label="random = 0.5")
    ax.set_ylim(0.4, max(0.7, float(np.nanmax(d["auc_vol"])) + 0.03))
    ax.set_xticks(x)
    ax.set_xticklabels(d["cfg"])
    ax.set_ylabel("Test AUC")
    ax.set_title("What Can the Model Predict? Volatility vs. Direction vs. HourLookup")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES_DIR / "fig2_auc.png", dpi=130)
    plt.close(fig)


def final_stage(raw, store, best, table, n_cand, args, sens=None):
    """Run test-set diagnostics for the selected configuration; write tables, figures and summary.md."""
    tf, h, name = best["tf"], int(best["horizon"]), best["strategy"]
    out = {"tf": tf, "horizon": h, "strategy": name, "n_candidates": n_cand}
    with settings(tf, h) as k:
        cost = DYNAMIC_COST
        df, data = prepare(raw, tf)
        tr, va, te = split3(data, h)
        S = store[(tf, h, name)]
        sig = make_signal(S["P_test"], te, S["thr"], S["rmin"])
        trades = run_backtest(df, frame(te, sig), cost)
        n = len(trades)
        out.update(thr=S["thr"], rmin=S["rmin"], atr_k=round(k, 3), val_tstat=float(best["tstat"]), test_trades=n)
        if n < 2:
            return out, "Too few test trades to analyse."

        mean_cost = float(trades["cost"].mean())
        net, gross = trades["pnl"].values, trades["pnl"].values + trades["cost"].values
        out["net_per_trade"], out["gross_per_trade"] = float(net.mean()), float(gross.mean())
        out["net_ci"] = block_mean_ci(net, 5, args.boot)
        out["gross_ci"] = block_mean_ci(gross, 5, args.boot)
        out["breakeven_cost"] = out["gross_per_trade"]
        high = run_backtest(df, frame(te, sig), cost, slippage=params.SLIPPAGE_SENSITIVITY)
        out["high_slippage"] = params.SLIPPAGE_SENSITIVITY
        out["net_per_trade_high_slip"] = float(high["pnl"].mean())
        out["net_ci_high_slip"] = block_mean_ci(high["pnl"].values, 5, args.boot)
        out["mean_cost_actual"] = mean_cost

        obs, null, p = perm_test(df, te, sig, args.perm)
        out.update(perm_obs=obs, perm_p=p, perm_p_adj=min(1.0, p * n_cand))

        yte = (te["label"] + 1).astype(int).values
        out["auc_vol"], out["auc_dir"] = aucs(S["P_test"], yte)
        out["auc_vol_ci"], out["auc_dir_ci"] = block_ci(S["P_test"], yte, max(48, 4 * h), args.auc_boot)

        sess = trades.assign(session=trades["entry_time"].dt.hour.map(lambda x: 0 if x < 7 else 1 if x < 13 else 2 if x < 21 else 3))
        sess_tab = (sess.assign(gross=sess["pnl"] + sess["cost"])
                    .groupby("session").agg(trades=("pnl", "size"), gross_per_trade=("gross", "mean"), net_per_trade=("pnl", "mean")))
        sess_tab.index = pd.Index([SESSION_NAMES[i] for i in sess_tab.index], name="session")
        sess_tab.to_csv(RES_DIR / "session_breakdown.csv")

        cs = pd.DataFrame({"cost": COST_GRID, "net_per_trade": [gross.mean() - c for c in COST_GRID]})
        cs["total_net"] = cs["net_per_trade"] * n
        cs.to_csv(RES_DIR / "cost_sensitivity.csv", index=False)

        wf, wf_tr = walk_forward(data, df, name, cost, args.folds)
        wf.to_csv(RES_DIR / "walk_forward.csv", index=False)
        out["wf_pos_folds"], out["wf_folds"] = int((wf["net_total"] > 0).sum()), len(wf)
        out["wf_net_total"] = float(wf["net_total"].sum())
        out["wf_net_total_high_slip"] = out["wf_net_total"] - (params.SLIPPAGE_SENSITIVITY - params.SLIPPAGE_ROUND_TRIP) * len(wf_tr)
        out["wf_gross_per_trade"] = float((wf_tr["pnl"] + wf_tr["cost"]).mean()) if len(wf_tr) else float("nan")

        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(trades["exit_time"], (trades["pnl"] + trades["cost"]).cumsum(), label="gross (before costs)", color="#2a9d8f")
        ax.plot(trades["exit_time"], trades["pnl"].cumsum(), label="net (after costs)", color="#e76f51")
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"Test Equity Curve: {name} {tf}/{h} ({n} trades)")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(RES_DIR / "fig3_equity.png", dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(null, bins=40, color="#9bb7d4")
        ax.axvline(obs, color="red", label=f"observed = {obs:.3f}  (p = {p:.3f})")
        ax.set_xlabel("mean gross PnL/trade under random direction assignment (USD/oz)")
        ax.set_title("Permutation Test: Does the Signal Carry Directional Information?")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RES_DIR / "fig4_permutation.png", dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(cs["cost"], cs["net_per_trade"], marker="o")
        ax.axhline(0, color="gray", lw=0.8)
        ax.axvline(out["breakeven_cost"], color="red", ls="--", label=f"breakeven ≈ {out['breakeven_cost']:.2f}")
        ax.set_xlabel("cost per trade (USD/oz)")
        ax.set_ylabel("mean net PnL per trade (USD/oz)")
        ax.set_title("Cost Sensitivity (Fixed Trade Entries)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(RES_DIR / "fig5_cost_sensitivity.png", dpi=130)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(wf["fold"].astype(str), wf["net_total"], color=["#2a9d8f" if v > 0 else "#e76f51" for v in wf["net_total"]])
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xlabel("walk-forward window")
        ax.set_ylabel("total net PnL (USD/oz)")
        ax.set_title("Stability Over Time (Walk-Forward)")
        fig.tight_layout()
        fig.savefig(RES_DIR / "fig6_walkforward.png", dpi=130)
        plt.close(fig)

        if name == "LightGBM":
            imp = pd.Series(S["model"].feature_importances_, index=FEATURE_COLS).sort_values().tail(12)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(imp.index, imp.values, color="#1f4e79")
            ax.set_title("Feature Importance (Gain)")
            fig.tight_layout()
            fig.savefig(RES_DIR / "fig7_importance.png", dpi=130)
            plt.close(fig)
        else:
            (RES_DIR / "fig7_importance.png").unlink(missing_ok=True)    # never leave another model's figure behind

    lk = table[(table.tf == tf) & (table.horizon == h) & (table.strategy == "HourLookup") & (table.split == "test")]
    lg = table[(table.tf == tf) & (table.horizon == h) & (table.strategy == name) & (table.split == "test")]
    extra_lines = []
    if len(lk) and len(lg):
        lk, lg = lk.iloc[0], lg.iloc[0]
        extra_lines.append(f"- Against HourLookup (test): log loss {lg['logloss']:.4f} vs {lk['logloss']:.4f}; "
                           f"volatility AUC {lg['auc_vol']:.3f} vs {lk['auc_vol']:.3f}; direction AUC {lg['auc_dir']:.3f} vs {lk['auc_dir']:.3f}")
    if sens is not None and len(sens):
        parts = []
        for _, r in sens.iterrows():
            parts.append(f">= {int(r['min_trades'])} trades: " + ("no candidate" if r["n_candidates"] == 0 else
                         f"{r['chosen']} (test {int(r['test_trades'])} trades, net per trade {r['test_net']:.2f})"))
        extra_lines.append("- Sensitivity to the minimum validation trade count: " + "; ".join(parts))

    evidence = out["perm_p_adj"] < 0.05 and out["net_ci"][0] > 0
    lines = [
        "# Experiment summary (generated)\n",
        f"- Candidates eligible for selection: **{n_cand}** (timeframe x horizon x model)",
        f"- Selected on validation: **{name}, {tf}, horizon {h} bars**, threshold {out['thr']}, volatility filter {out['rmin']}",
        f"- Validation t-statistic: {out['val_tstat']:.2f}",
        f"- Test: **{n} trades**; gross trading expectancy {out['gross_per_trade']:.3f} "
        f"(95% CI {out['gross_ci'][0]:.3f} to {out['gross_ci'][1]:.3f}) USD/oz",
        f"- Net trading expectancy (mean transaction-cost drag {mean_cost:.2f}): {out['net_per_trade']:.3f} "
        f"(95% CI {out['net_ci'][0]:.3f} to {out['net_ci'][1]:.3f})",
        f"- Break-even cost: {out['breakeven_cost']:.3f} USD/oz",
        f"- Slippage sensitivity ({out['high_slippage']:.2f} USD/oz, same trades): net trading expectancy "
        f"{out['net_per_trade_high_slip']:.3f} (95% CI {out['net_ci_high_slip'][0]:.3f} to {out['net_ci_high_slip'][1]:.3f}); "
        f"walk-forward total {out['wf_net_total_high_slip']:.2f}",
        f"- Direction permutation test: p = {out['perm_p']:.4f}; Bonferroni x{n_cand}: p = {out['perm_p_adj']:.4f}",
        f"- Walk-forward: {out['wf_pos_folds']}/{out['wf_folds']} windows with positive net PnL; total {out['wf_net_total']:.2f} USD/oz",
        f"- Volatility AUC (flat vs. active): {out['auc_vol']:.3f} (95% CI {out['auc_vol_ci'][0]:.3f} to {out['auc_vol_ci'][1]:.3f})",
        f"- Direction AUC: {out['auc_dir']:.3f} (95% CI {out['auc_dir_ci'][0]:.3f} to {out['auc_dir_ci'][1]:.3f})",
        *extra_lines,
        "",
        "## Conclusion",
        ("The test period shows statistical evidence of a net edge; it still needs confirmation on new data."
         if evidence else
         "**No statistical evidence of a net edge** (the confidence interval includes zero or the adjusted p-value is not below 0.05)."),
        "",
        "Execution: Bid/Ask on bar data with one spread value per bar (resampled bars use the mean M5 spread); "
        "the order of SL and TP inside a bar is unknown, so SL is assumed first.",
        "",
        "Limitations: the block bootstrap does not capture trend differences between train and test, so intervals may be optimistic; "
        "one symbol, one broker, one period; Bonferroni is conservative because candidates are correlated.",
    ]
    (RES_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return out, "\n".join(lines)


def write_protocol(args, tfs, horizons) -> None:
    """Write protocol.json from the constants used by this run."""
    protocol = {
        "version": "v2.1",
        "lightgbm_model": "mean probability of deterministic models over seeds['ensemble']",
        "tfs": tfs, "horizons": horizons, "split": [params.TRAIN_FRAC, params.VAL_FRAC],
        "gap_min_hours": params.GAP_MIN_HOURS, "expected_bars": EXPECTED_BARS,
        "execution": "bid_ask: buy at Ask, sell at Bid; short SL/TP/exit on Bid + bar spread; SL first",
        "cost": "dynamic", "slippage_sensitivity": params.SLIPPAGE_SENSITIVITY, "point": params.POINT, "spread_floor_points": params.SPREAD_FLOOR_POINTS,
        "slippage_round_trip": params.SLIPPAGE_ROUND_TRIP,
        "thr_grid": params.THR_GRID, "rmin_grid": RMIN_GRID, "min_trades_sel": MIN_TRADES_SEL,
        "selection_rule": "max t-stat of net PnL per trade on validation",
        "permutations": args.perm, "trade_boot": args.boot, "auc_boot": args.auc_boot,
        "config_ci_boot": args.ci_boot, "walk_forward_folds": args.folds,
        "seeds": params.SEEDS,
    }
    (RES_DIR / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


def main():
    """Run the grid, select on validation and write all results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="horizon 12 only with few resamples")
    ap.add_argument("--tfs", default="M5,M15,H1")
    ap.add_argument("--horizons", default="6,12,24")
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--auc-boot", type=int, default=500, dest="auc_boot")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ci-boot", type=int, default=300, dest="ci_boot", help="bootstrap draws for per-configuration CIs")
    args = ap.parse_args()
    if args.quick:
        args.horizons, args.perm, args.boot, args.auc_boot, args.folds, args.ci_boot = "12", 200, 1000, 100, 3, 50
    tfs = args.tfs.split(",")
    horizons = [int(x) for x in args.horizons.split(",")]

    RES_DIR.mkdir(exist_ok=True)
    raw = load_raw()
    sp = raw["spread"] * params.POINT
    print(f"Raw data: {len(raw)} M5 bars | grid: {tfs} x {horizons}")
    print(f"Dynamic cost: per-bar spread + {params.SLIPPAGE_ROUND_TRIP} slippage per round trip | spread (USD/oz): "
          f"median {sp.median():.3f}, p05 {sp.quantile(0.05):.3f}, p95 {sp.quantile(0.95):.3f}")
    zero_share = float((raw["spread"] <= 0).mean())
    if zero_share > 0.01:
        print(f"WARNING: {zero_share:.1%} of bars have zero spread; consider SPREAD_FLOOR_POINTS in params.py.")

    resample_report(raw, tfs)
    rows, store = [], {}
    for tf in tfs:
        for h in horizons:
            print(f"  running {tf} / horizon {h} ...", flush=True)
            r, s = process_config(raw, tf, h, args.ci_boot)
            rows += r
            store.update(s)
    table = pd.DataFrame(rows)
    table.to_csv(RES_DIR / "experiment_table.csv", index=False)
    write_protocol(args, tfs, horizons)
    write_manifest(RES_DIR)

    sens = sensitivity_min_trades(table)
    sens.to_csv(RES_DIR / "min_trades_sensitivity.csv", index=False)
    print("\n===== SENSITIVITY TO MINIMUM TRADES (selected on validation, reported on test) =====")
    print(sens.round(3).to_string(index=False))

    show = ["tf", "horizon", "strategy", "split", "thr", "rmin", "trades", "gross_per_trade", "net_per_trade", "auc_vol", "auc_dir", "logloss"]
    print("\n===== RESULTS (USD/oz; gross = before costs) =====")
    print(table[table.strategy != "EMA cross"][show].round(3).to_string(index=False))
    print("\n(HourLookup uses only the hour of day and is a forecast baseline, so it has no trades)")

    fig_timeframes(table, typical_cost(raw))
    fig_auc(table)

    cand = table[(table.split == "val") & table.strategy.isin(MODELS) & (table.trades >= MIN_TRADES_SEL)]
    if cand.empty:
        print("\nNo configuration has enough validation trades; lower MIN_TRADES_SEL or use more data.")
        return
    best = cand.sort_values("tstat", ascending=False).iloc[0]
    print(f"\nSelected on VALIDATION: {best['strategy']} {best['tf']} horizon {int(best['horizon'])} "
          f"(t = {best['tstat']:.2f}). Analysing on test ...", flush=True)
    out, text = final_stage(raw, store, best, table, len(cand), args, sens)
    print("\n" + text)
    json.dump(out, open(RES_DIR / "chosen.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nSaved tables, figures and summary to {RES_DIR}")


if __name__ == "__main__":
    main()