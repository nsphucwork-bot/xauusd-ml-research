"""Giai đoạn nghiên cứu: so sánh khung thời gian và chân trời dự báo theo MỘT giao thức cố định.

Phiên bản v2 (sửa luật khoảng trống, chi phí động theo spread thực). Giao thức (khai báo TRƯỚC khi xem kết quả test):
  1. Mỗi cấu hình (khung thời gian x chân trời) dùng cùng pipeline: clean -> features -> labels -> chia theo thời gian.
  2. Ngưỡng xác suất và bộ lọc biến động chỉ được chọn trên tập VALIDATION.
  3. Cấu hình được chọn = cấu hình có thống kê t của lãi/lệnh (sau chi phí) cao nhất trên validation.
  4. Tập TEST chỉ dùng để báo cáo. Kèm: khoảng tin cậy bootstrap, kiểm định hoán vị (p-value),
     hiệu chỉnh đa so sánh (Bonferroni), độ nhạy chi phí, walk-forward nhiều cửa sổ, phân tích theo phiên.
Chạy:  python experiments.py            (đầy đủ)
       python experiments.py --quick    (nhanh, để thử)"""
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
from clean import clean, load_raw
from ensemble import fit_ensemble
from features import FEATURE_COLS, build_features
from labels import make_labels
from manifest import write_manifest
from signals import predict_probs, probs_to_signal

warnings.filterwarnings("ignore")

RES_DIR = config.BASE_DIR / "results"
RULE = {"M15": "15min", "H1": "1h"}            # M5 dùng nguyên dữ liệu gốc
RMIN_GRID = [0.0, 3.0, 5.0, 8.0]               # bộ lọc: chỉ vào lệnh khi (khoảng SL/TP) >= RMIN x chi phí
COST_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
MIN_TRADES_SEL = 20                            # số lệnh tối thiểu trên validation để được xét
SESSION_NAMES = {0: "Á (0-7h)", 1: "Âu (7-13h)", 2: "Mỹ (13-21h)", 3: "Cuối ngày (21-24h)"}
MODELS = ["LogReg", "LightGBM"]


# ------------------------------------------------------------------ tiện ích
def get_cost():
    """v2: None = chi phí ĐỘNG theo spread thực của từng nến (xem backtest.py)."""
    return None


def typical_cost(raw: pd.DataFrame) -> float:
    """Chi phí điển hình mỗi lệnh (USD/oz) chỉ để vẽ đường tham chiếu: spread trung vị + trượt giá."""
    return float(raw["spread"].median() * params.POINT + params.SLIPPAGE_PRICE)


@contextmanager
def settings(tf: str, horizon: int):
    """Tạm đổi tham số toàn cục để dùng lại ĐÚNG code của các ngày trước.
    Ngưỡng nhãn = SL = TP = sqrt(horizon/12) x ATR: giữ xác suất 'chạm ngưỡng' xấp xỉ nhau giữa các chân trời."""
    old = (config.TIMEFRAME, params.HORIZON_BARS, params.ATR_K, params.SL_ATR, params.TP_ATR)
    k = math.sqrt(horizon / 12)
    config.TIMEFRAME, params.HORIZON_BARS, params.ATR_K, params.SL_ATR, params.TP_ATR = tf, horizon, k, k, k
    try:
        yield k
    finally:
        config.TIMEFRAME, params.HORIZON_BARS, params.ATR_K, params.SL_ATR, params.TP_ATR = old


EXPECTED_BARS = {"M15": 3, "H1": 12}   # số nến M5 con phải có trong mỗi nến gộp


def resample(raw: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Gộp M5 -> M15/H1. v2: chỉ giữ nến gộp ĐỦ số nến con (bar_count), loại nến thiếu dữ liệu.
    Lưu ý: nến gộp cuối cùng thường chưa đủ nến con nên bị loại ở đây, và clean() lại bỏ thêm 1 nến cuối (ảnh hưởng không đáng kể)."""
    if tf == "M5":
        return raw
    g = raw.set_index("time").resample(RULE[tf], label="left", closed="left")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "tick_volume": g["tick_volume"].sum(),
                        "spread": g["spread"].mean(), "real_volume": g["real_volume"].sum(),
                        "bar_count": g["open"].count()})
    out = out[out["bar_count"] == EXPECTED_BARS[tf]]
    return out.drop(columns="bar_count").reset_index()


def resample_report(raw: pd.DataFrame, tfs) -> None:
    for tf in tfs:
        if tf == "M5":
            continue
        cnt = raw.set_index("time").resample(RULE[tf], label="left", closed="left")["open"].count()
        cnt = cnt[cnt > 0]
        bad = int((cnt != EXPECTED_BARS[tf]).sum())
        print(f"Kiểm tra bar_count {tf}: {len(cnt)} nến gộp, loại {bad} nến thiếu nến con ({bad / max(len(cnt), 1):.2%})")


def prepare(raw: pd.DataFrame, tf: str):
    """Gọi bên trong settings(). Trả về (df đã clean, dataset có feature + nhãn)."""
    with contextlib.redirect_stdout(io.StringIO()):
        df = clean(resample(raw, tf))
    feats = build_features(df)
    lab = make_labels(df, feats["atr"])
    base = [c for c in ["time", "open", "high", "low", "close", "tick_volume", "spread"] if c in df.columns]
    data = pd.concat([df[base], feats, lab, df[["gap_before"]]], axis=1)
    data[FEATURE_COLS] = data[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=FEATURE_COLS + ["label", "atr"]).reset_index(drop=True)
    return df, data


def split3(data: pd.DataFrame, purge: int):
    n = len(data)
    i1 = int(n * params.TRAIN_FRAC)
    i2 = int(n * (params.TRAIN_FRAC + params.VAL_FRAC))
    return data.iloc[: i1 - purge], data.iloc[i1: i2 - purge], data.iloc[i2:]


def tstat(x) -> float:
    x = np.asarray(x, float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return -np.inf
    return x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))


def frame(ds: pd.DataFrame, sig: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"time": ds["time"].values, "signal": sig, "atr": ds["atr"].values})


def make_signal(P: np.ndarray, ds: pd.DataFrame, thr: float, rmin: float, cost: float) -> np.ndarray:
    sig = probs_to_signal(P, thr)
    barrier = params.SL_ATR * ds["atr"].values            # khoảng cách SL/TP (USD/oz)
    # v2: chi phí tại thời điểm ra tín hiệu = spread của nến tín hiệu (đã biết lúc quyết định) + trượt giá
    c_now = np.maximum(ds["spread"].values.astype(float), params.SPREAD_FLOOR_POINTS) * params.POINT + params.SLIPPAGE_PRICE
    sig[barrier / c_now < rmin] = 0                       # lọc: bỏ tín hiệu khi biến động quá nhỏ so với chi phí
    return sig


def summarize(trades: pd.DataFrame, cost: float) -> dict:
    m = metrics(trades)
    n = m["trades"]
    m["gross_per_trade"] = (trades["pnl"] + trades["cost"]).mean() if n else np.nan
    m["mean_cost"] = trades["cost"].mean() if n else np.nan
    m["net_per_trade"] = m["avg_pnl"]
    m["tstat"] = tstat(trades["pnl"]) if n else -np.inf
    return m


def select_params(P_val, va, df, cost):
    """Chọn (ngưỡng, bộ lọc) trên VALIDATION theo thống kê t. Trả về (thr, rmin, dùng_phương_án_dự_phòng)."""
    best, fb = None, None
    for thr in params.THR_GRID:
        for rmin in RMIN_GRID:
            t = run_backtest(df, frame(va, make_signal(P_val, va, thr, rmin, cost)), cost)
            n = len(t)
            if fb is None or n > fb[0]:
                fb = (n, thr, rmin)
            if n >= MIN_TRADES_SEL:
                ts = tstat(t["pnl"])
                if best is None or ts > best[0]:
                    best = (ts, thr, rmin)
    return (best[1], best[2], False) if best else (fb[1], fb[2], True)


def aucs(P: np.ndarray, y: np.ndarray):
    """auc_vol: nhận ra nến 'đi ngang' (dự báo biến động). auc_dir: đoán hướng giữa các nến có biến động."""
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
    x = ds["ema10_20"]
    prev = x.shift(1)
    sig = np.zeros(len(ds), dtype=int)
    sig[((x > 0) & (prev <= 0)).values] = 1
    sig[((x < 0) & (prev >= 0)).values] = -1
    return sig


# ------------------------------------------------------------------ baseline, khoảng tin cậy, độ nhạy
def hour_lookup_probs(tr: pd.DataFrame, ds: pd.DataFrame, alpha: float = 1.0) -> np.ndarray:
    """Baseline 'bảng tra biến động theo giờ': P(lớp | giờ UTC) đếm trên TRAIN (làm mượt Laplace).
    Cột theo thứ tự [-1, 0, +1]. Không dùng feature nào khác ngoài giờ trong ngày."""
    y = (tr["label"] + 1).astype(int).values
    h_tr = tr["time"].dt.hour.values
    counts = np.full((24, 3), alpha)
    for k in (0, 1, 2):
        np.add.at(counts[:, k], h_tr[y == k], 1)
    P = counts / counts.sum(axis=1, keepdims=True)
    return P[ds["time"].dt.hour.values]


def block_ci(P, y, block, n_boot, seed=params.SEEDS["auc_boot"]):
    """Circular block bootstrap cho AUC: lấy từng khối hàng liên tiếp để giữ tương quan do nhãn chồng lấn.
    Lưu ý: không bắt được khác biệt xu hướng giữa giai đoạn train và test, nên vẫn có thể hơi lạc quan."""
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
    """Circular block bootstrap cho trung bình lãi/lệnh (khối gồm vài lệnh liên tiếp)."""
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
    """Chọn lại cấu hình trên validation với các ngưỡng số lệnh tối thiểu khác nhau: kết quả chọn có ổn định không?"""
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


# ------------------------------------------------------------------ giai đoạn 1: quét cấu hình
def process_config(raw, tf, h, ci_boot):
    rows, store = [], {}
    with settings(tf, h) as k:
        cost = get_cost()
        df, data = prepare(raw, tf)
        tr, va, te = split3(data, h)
        flat_pct = float((data["label"] == 0).mean())
        ys = {s: (d["label"] + 1).astype(int).values for s, d in (("val", va), ("test", te))}
        common = dict(tf=tf, horizon=h, atr_k=round(k, 3), n_rows=len(data), flat_pct=round(flat_pct, 3))
        block = max(48, 4 * h)

        def add_row(name, s, P, t, thr, rmin, fb):
            row = {**common, "strategy": name, "split": s, "thr": thr, "rmin": rmin, "fallback": fb}
            if t is not None:
                row.update(summarize(t, cost))
                if s == "test" and len(t) >= 2:                    # v2: KTC block-bootstrap cho MỌI cấu hình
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
                t = run_backtest(df, frame(d, make_signal(P[s], d, thr, rmin, cost)), cost)
                add_row(name, s, P[s], t, thr, rmin, fb)
            store[(tf, h, name)] = dict(model=m, P_val=P["val"], P_test=P["test"], thr=thr, rmin=rmin)

        for s, d in (("val", va), ("test", te)):                       # baseline chất lượng: bảng tra biến động theo giờ
            add_row("HourLookup", s, hour_lookup_probs(tr, d), None, np.nan, np.nan, False)

        for s, d in (("val", va), ("test", te)):                       # baseline chiến lược: EMA cross
            t = run_backtest(df, frame(d, ema_cross_signal(d)), cost)
            add_row("EMA cross", s, None, t, np.nan, 0.0, False)
    return rows, store


# ------------------------------------------------------------------ thống kê
def perm_test(df, te, sig, n_perm, seed=params.SEEDS["perm"]):
    """H0: tín hiệu không mang thông tin về HƯỚNG giá. Giữ nguyên thời điểm có tín hiệu, gán hướng ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    obs_trades = run_backtest(df, frame(te, sig), 0.0)
    obs = obs_trades["pnl"].mean()
    idx = np.flatnonzero(sig != 0)
    null = []
    for _ in range(n_perm):
        s = np.zeros_like(sig)
        s[idx] = rng.choice([-1, 1], size=len(idx))
        t = run_backtest(df, frame(te, s), 0.0)
        if len(t):
            null.append(t["pnl"].mean())
    null = np.array(null)
    p = (1 + (null >= obs).sum()) / (1 + len(null))
    return float(obs), null, float(p)


def walk_forward(data, df, name, cost, n_folds):
    n, purge = len(data), params.HORIZON_BARS
    edges = np.linspace(int(n * 0.5), n, n_folds + 1).astype(int)
    out, all_tr = [], []
    for k in range(n_folds):
        a, b = edges[k], edges[k + 1]
        fit_end = a - purge
        cut = int(fit_end * 0.8)
        tr, va, te = data.iloc[: cut - purge], data.iloc[cut:fit_end], data.iloc[a:b]
        m = fit_model(name, tr, va)
        thr, rmin, _ = select_params(predict_probs(m, va[FEATURE_COLS]), va, df, cost)
        t = run_backtest(df, frame(te, make_signal(predict_probs(m, te[FEATURE_COLS]), te, thr, rmin, cost)), cost)
        all_tr.append(t)
        out.append(dict(fold=k + 1, start=str(te["time"].iloc[0])[:10], end=str(te["time"].iloc[-1])[:10], thr=thr,
                        rmin=rmin, trades=len(t), net_total=float(t["pnl"].sum()),
                        net_per_trade=float(t["pnl"].mean()) if len(t) else np.nan,
                        gross_per_trade=float((t["pnl"] + t["cost"]).mean()) if len(t) else np.nan))
    return pd.DataFrame(out), pd.concat(all_tr, ignore_index=True)


# ------------------------------------------------------------------ hình (English labels)
def fig_timeframes(table, ref_cost):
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


# ------------------------------------------------------------------ giai đoạn 2: phân tích sâu cấu hình được chọn
def final_stage(raw, store, best, table, n_cand, args, sens=None):
    tf, h, name = best["tf"], int(best["horizon"]), best["strategy"]
    out = {"tf": tf, "horizon": h, "strategy": name, "n_candidates": n_cand}
    with settings(tf, h) as k:
        cost = get_cost()
        df, data = prepare(raw, tf)
        tr, va, te = split3(data, h)
        S = store[(tf, h, name)]
        sig = make_signal(S["P_test"], te, S["thr"], S["rmin"], cost)
        trades = run_backtest(df, frame(te, sig), cost)
        n = len(trades)
        out.update(thr=S["thr"], rmin=S["rmin"], atr_k=round(k, 3), val_tstat=float(best["tstat"]), test_trades=n)
        if n < 2:
            return out, "Quá ít lệnh trên tập test để kiểm định."

        mean_cost = float(trades["cost"].mean())
        net, gross = trades["pnl"].values, trades["pnl"].values + trades["cost"].values
        out["net_per_trade"], out["gross_per_trade"] = float(net.mean()), float(gross.mean())
        out["net_ci"] = block_mean_ci(net, 5, args.boot)
        out["gross_ci"] = block_mean_ci(gross, 5, args.boot)
        out["breakeven_cost"] = out["gross_per_trade"]
        out["mean_cost_actual"] = mean_cost

        obs, null, p = perm_test(df, te, sig, args.perm)
        out.update(perm_obs=obs, perm_p=p, perm_p_adj=min(1.0, p * n_cand))

        yte = (te["label"] + 1).astype(int).values
        out["auc_vol"], out["auc_dir"] = aucs(S["P_test"], yte)
        out["auc_vol_ci"], out["auc_dir_ci"] = block_ci(S["P_test"], yte, max(48, 4 * h), args.auc_boot)

        sess = trades.assign(session=trades["entry_time"].dt.hour.map(lambda x: 0 if x < 7 else 1 if x < 13 else 2 if x < 21 else 3))
        sess_tab = (sess.assign(gross=sess["pnl"] + sess["cost"])
                    .groupby("session").agg(trades=("pnl", "size"), gross_per_trade=("gross", "mean"), net_per_trade=("pnl", "mean")))
        sess_tab.index = [SESSION_NAMES[i] for i in sess_tab.index]
        sess_tab.to_csv(RES_DIR / "session_breakdown.csv")

        cs = pd.DataFrame({"cost": COST_GRID, "net_per_trade": [gross.mean() - c for c in COST_GRID]})
        cs["total_net"] = cs["net_per_trade"] * n
        cs.to_csv(RES_DIR / "cost_sensitivity.csv", index=False)

        wf, wf_tr = walk_forward(data, df, name, cost, args.folds)
        wf.to_csv(RES_DIR / "walk_forward.csv", index=False)
        out["wf_pos_folds"], out["wf_folds"] = int((wf["net_total"] > 0).sum()), len(wf)
        out["wf_net_total"] = float(wf["net_total"].sum())
        out["wf_gross_per_trade"] = float((wf_tr["pnl"] + wf_tr["cost"]).mean()) if len(wf_tr) else float("nan")

        # ---- hình (English labels)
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

    lk = table[(table.tf == tf) & (table.horizon == h) & (table.strategy == "HourLookup") & (table.split == "test")]
    lg = table[(table.tf == tf) & (table.horizon == h) & (table.strategy == name) & (table.split == "test")]
    extra_lines = []
    if len(lk) and len(lg):
        lk, lg = lk.iloc[0], lg.iloc[0]
        extra_lines.append(f"- So với bảng tra biến động theo giờ (test): logloss {lg['logloss']:.4f} so với {lk['logloss']:.4f}; "
                           f"AUC biến động {lg['auc_vol']:.3f} so với {lk['auc_vol']:.3f}; AUC hướng {lg['auc_dir']:.3f} so với {lk['auc_dir']:.3f}")
    if sens is not None and len(sens):
        parts = []
        for _, r in sens.iterrows():
            parts.append(f">= {int(r['min_trades'])} lệnh: " + ("không có ứng viên" if r["n_candidates"] == 0 else
                         f"{r['chosen']} (test {int(r['test_trades'])} lệnh, lãi/lệnh sau chi phí {r['test_net']:.2f})"))
        extra_lines.append("- Độ nhạy theo số lệnh tối thiểu (chọn trên validation): " + "; ".join(parts))

    # ---- kết luận tự động, trung thực
    evidence = out["perm_p_adj"] < 0.05 and out["net_ci"][0] > 0
    lines = [
        f"# Tóm tắt thí nghiệm (tự sinh)\n",
        f"- Số cấu hình ứng viên được xét: **{n_cand}** (khung thời gian x chân trời x mô hình)",
        f"- Cấu hình chọn trên validation: **{name}, {tf}, chân trời {h} nến**, ngưỡng {out['thr']}, bộ lọc biến động {out['rmin']}",
        f"- Thống kê t trên validation: {out['val_tstat']:.2f}",
        f"- Tập test: **{n} lệnh**; lãi/lệnh trước chi phí {out['gross_per_trade']:.3f} "
        f"(KTC 95%: {out['gross_ci'][0]:.3f} đến {out['gross_ci'][1]:.3f}) USD/oz",
        f"- Lãi/lệnh sau chi phí (động, trung bình {mean_cost:.2f}): {out['net_per_trade']:.3f} (KTC 95%: {out['net_ci'][0]:.3f} đến {out['net_ci'][1]:.3f})",
        f"- Chi phí hòa vốn: {out['breakeven_cost']:.3f} USD/oz",
        f"- Kiểm định hoán vị (hướng giá): p = {out['perm_p']:.4f}; sau hiệu chỉnh Bonferroni x{n_cand}: p = {out['perm_p_adj']:.4f}",
        f"- Walk-forward: {out['wf_pos_folds']}/{out['wf_folds']} cửa sổ có lãi sau chi phí; tổng {out['wf_net_total']:.2f} USD/oz",
        f"- AUC nhận ra nến đi ngang (biến động): {out['auc_vol']:.3f} (KTC {out['auc_vol_ci'][0]:.3f} đến {out['auc_vol_ci'][1]:.3f})",
        f"- AUC đoán hướng giá: {out['auc_dir']:.3f} (KTC {out['auc_dir_ci'][0]:.3f} đến {out['auc_dir_ci'][1]:.3f})",
        *extra_lines,
        "",
        "## Kết luận",
        ("Có bằng chứng thống kê về lợi thế sau chi phí trên tập test. Cần kiểm chứng thêm trên dữ liệu mới (demo) trước khi tin."
         if evidence else
         "**Không có bằng chứng thống kê về lợi thế sau chi phí** (khoảng tin cậy chứa 0 hoặc p sau hiệu chỉnh không đạt 0.05). "
         "Đây là kết luận hợp lệ cho bài toán này."),
        "",
        "Giới hạn: block-bootstrap không bắt được khác biệt xu hướng giữa giai đoạn train và test nên vẫn có thể lạc quan; "
        "một mã (XAUUSD), một broker, một giai đoạn; "
        "Bonferroni khá thận trọng vì các ứng viên tương quan với nhau.",
    ]
    (RES_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    return out, "\n".join(lines)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Chỉ chân trời 12, ít lần lặp (để thử nhanh)")
    ap.add_argument("--tfs", default="M5,M15,H1")
    ap.add_argument("--horizons", default="6,12,24")
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--auc-boot", type=int, default=500, dest="auc_boot")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ci-boot", type=int, default=300, dest="ci_boot", help="Số lần block-bootstrap cho KTC của mọi cấu hình")
    args = ap.parse_args()
    if args.quick:
        args.horizons, args.perm, args.boot, args.auc_boot, args.folds, args.ci_boot = "12", 200, 1000, 100, 3, 50
    tfs = args.tfs.split(",")
    horizons = [int(x) for x in args.horizons.split(",")]

    RES_DIR.mkdir(exist_ok=True)
    raw = load_raw()
    sp = raw["spread"] * params.POINT
    print(f"Dữ liệu gốc: {len(raw)} nến M5 | các cấu hình: {tfs} x {horizons}")
    print(f"Chi phí ĐỘNG (v2): spread thực từng nến + trượt giá {params.SLIPPAGE_PRICE} | spread (USD/oz): "
          f"trung vị {sp.median():.3f}, p05 {sp.quantile(0.05):.3f}, p95 {sp.quantile(0.95):.3f}")
    zero_share = float((raw["spread"] <= 0).mean())
    if zero_share > 0.01:
        print(f"CẢNH BÁO: {zero_share:.1%} nến có spread = 0 (có thể thiếu số liệu). Cân nhắc đặt SPREAD_FLOOR_POINTS trong params.py.")

    resample_report(raw, tfs)
    rows, store = [], {}
    for tf in tfs:
        for h in horizons:
            print(f"  đang chạy {tf} / chân trời {h} ...", flush=True)
            r, s = process_config(raw, tf, h, args.ci_boot)
            rows += r
            store.update(s)
    table = pd.DataFrame(rows)
    table.to_csv(RES_DIR / "experiment_table.csv", index=False)
    json.dump({"version": "v2.1-step1",
               "lightgbm_model": "mean probability of deterministic models over seeds['ensemble']",
               "changes_vs_v1": ["gap rule: only gaps >= GAP_MIN_HOURS are excluded (daily 1h break allowed)",
                                 "dynamic cost = bar spread x POINT + fixed slippage (long: entry bar, short: exit bar)",
                                 "resample keeps only complete bars (M15: 3 sub-bars, H1: 12 sub-bars)",
                                 "added HourLookup baseline, min-trades sensitivity (20/50/100), block-bootstrap CI for all configs"],
               "gap_min_hours": params.GAP_MIN_HOURS, "point": params.POINT, "slippage": params.SLIPPAGE_PRICE,
               "tfs": tfs, "horizons": horizons, "rmin_grid": RMIN_GRID, "thr_grid": params.THR_GRID,
               "min_trades_sel": MIN_TRADES_SEL, "cost": "dynamic", "split": [params.TRAIN_FRAC, params.VAL_FRAC],
               "selection_rule": "max t-stat of net pnl/trade on validation; test reported once",
               "seeds": params.SEEDS}, open(RES_DIR / "protocol.json", "w"), indent=2)
    write_manifest(RES_DIR)

    sens = sensitivity_min_trades(table)
    sens.to_csv(RES_DIR / "min_trades_sensitivity.csv", index=False)
    print("\n===== ĐỘ NHẠY THEO SỐ LỆNH TỐI THIỂU (chọn trên validation, báo cáo test) =====")
    print(sens.round(3).to_string(index=False))

    show = ["tf", "horizon", "strategy", "split", "thr", "rmin", "trades", "gross_per_trade", "net_per_trade", "auc_vol", "auc_dir", "logloss"]
    print("\n===== BẢNG KẾT QUẢ (USD/oz; gross = trước chi phí) =====")
    print(table[table.strategy != "EMA cross"][show].round(3).to_string(index=False))
    print("\n(HourLookup = baseline chỉ dùng giờ trong ngày; không có cột lệnh vì chỉ để so chất lượng dự báo)")

    fig_timeframes(table, typical_cost(raw))
    fig_auc(table)

    cand = table[(table.split == "val") & table.strategy.isin(MODELS) & (table.trades >= MIN_TRADES_SEL)]
    if cand.empty:
        print("\nKhông cấu hình nào đủ số lệnh trên validation để xét. Hạ MIN_TRADES_SEL hoặc dùng nhiều dữ liệu hơn.")
        return
    best = cand.sort_values("tstat", ascending=False).iloc[0]
    print(f"\nCấu hình chọn trên VALIDATION: {best['strategy']} {best['tf']} chân trời {int(best['horizon'])} "
          f"(t = {best['tstat']:.2f}). Đang phân tích sâu trên test ...", flush=True)
    out, text = final_stage(raw, store, best, table, len(cand), args, sens)
    print("\n" + text)
    json.dump(out, open(RES_DIR / "chosen.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nĐã lưu bảng, hình và tóm tắt vào thư mục: {RES_DIR}")


if __name__ == "__main__":
    main()