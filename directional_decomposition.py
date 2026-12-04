"""Long/Short decomposition of the H1/24 LogReg test trades against drift and random-direction benchmarks.

Usage: python directional_decomposition.py; writes results/directional_decomposition.csv.
All values are USD per ounce. Descriptive analysis of an already examined test period.
"""
import numpy as np
import pandas as pd

import experiments as ex
import params
from backtest import simulate_trade
from features import FEATURE_COLS
from signals import predict_probs

TF, HORIZON, MODEL = "H1", 24, "LogReg"
SIDES = (("all", (1, -1)), ("long", (1,)), ("short", (-1,)))


def drawdown_window(pnl) -> slice:
    """Return the trades after the equity peak up to the trough of the largest drawdown (as in metrics)."""
    equity = np.cumsum(np.asarray(pnl, float))
    if len(equity) == 0:
        return slice(0, 0)
    drop = np.maximum.accumulate(equity) - equity
    trough = int(drop.argmax())
    peak = int(equity[: trough + 1].argmax())
    return slice(peak + 1, trough + 1)


def holding_bars(df: pd.DataFrame, trades: pd.DataFrame) -> np.ndarray:
    """Return bars held, counting both the entry bar and the exit bar."""
    index = pd.Index(df["time"])
    return index.get_indexer(trades["exit_time"]) - index.get_indexer(trades["entry_time"]) + 1


def side_rows(df: pd.DataFrame, trades: pd.DataFrame, group: str) -> list:
    """Summarise a trade list overall and by side; drawdown PnL refers to the whole list's worst drawdown."""
    held = holding_bars(df, trades)
    inside = np.zeros(len(trades), bool)
    inside[drawdown_window(trades["pnl"])] = True
    rows = []
    for name, sides in SIDES:
        mask = trades["dir"].isin(sides).to_numpy()
        t = trades[mask]
        m = ex.summarize(t)
        rows.append({"group": group, "side": name, "trades": len(t),
                     "share_pct": 100 * len(t) / len(trades) if len(trades) else np.nan,
                     "win_rate": m["win_rate"], "gross_per_trade": m["gross_per_trade"],
                     "net_per_trade": m["net_per_trade"], "total_net": m["total_net"],
                     "profit_factor": m["profit_factor"],
                     "avg_holding_bars": held[mask].mean() if len(t) else np.nan,
                     "pnl_in_max_drawdown": float(trades["pnl"][mask & inside].sum())})
    return rows


def outcomes(df: pd.DataFrame, entries: np.ndarray, atr: np.ndarray, gross: bool = False) -> dict:
    """Simulate every entry independently as long and as short; return PnL per side, overlap allowed.

    entries holds signal-bar positions in df. gross: zero spread and zero slippage.
    """
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    spread = np.maximum(df["spread"].to_numpy(float), params.SPREAD_FLOOR_POINTS) * params.POINT
    sp = np.zeros(len(df)) if gross else spread
    slip = 0.0 if gross else params.SLIPPAGE_ROUND_TRIP
    out = {}
    for side in (1, -1):
        pnl = []
        for p, a in zip(entries, atr):
            price, _, _ = simulate_trade(o, h, l, c, sp, p, p + params.HORIZON_BARS, side,
                                         params.SL_ATR * a, params.TP_ATR * a)
            entry = o[p + 1] + (sp[p + 1] if side == 1 else 0.0)
            pnl.append(side * (price - entry) - slip)
        out[side] = np.array(pnl)
    return out


def permute(pnl: dict, direction: np.ndarray, n_perm: int, seed: int):
    """Shuffle directions over fixed entries, keeping the long and short counts; return (observed, null means)."""
    rng = np.random.default_rng(seed)

    def mean_of(d):
        return float(np.where(d == 1, pnl[1], pnl[-1]).mean())

    null = np.array([mean_of(rng.permutation(direction)) for _ in range(n_perm)])
    return mean_of(direction), null


def permutation_row(metric: str, observed: float, null: np.ndarray, direction: np.ndarray) -> dict:
    """Return one CSV row describing where the observed mean falls in the null distribution."""
    return {"group": f"permutation_{metric}", "side": "all", "trades": len(direction),
            "long_trades": int((direction == 1).sum()), "short_trades": int((direction == -1).sum()),
            "observed": observed, "null_mean": null.mean(), "null_p95": np.percentile(null, 95),
            "percentile": 100 * float((null < observed).mean()),
            "p_value": (1 + int((null >= observed).sum())) / (1 + len(null)), "permutations": len(null)}


def buy_and_hold(df: pd.DataFrame, first: int, last: int) -> dict:
    """Buy at the Ask open after the first test signal bar and sell at the Bid close of the last reachable bar."""
    entry = df["open"].iloc[first + 1] + df["spread"].iloc[first + 1] * params.POINT
    pnl = df["close"].iloc[last] - entry - params.SLIPPAGE_ROUND_TRIP
    return {"group": "buy_and_hold", "side": "long", "trades": 1, "net_per_trade": pnl, "total_net": pnl,
            "return_pct": 100 * pnl / entry, "avg_holding_bars": last - first,
            "start": str(df["time"].iloc[first + 1]), "end": str(df["time"].iloc[last])}


def main(n_perm: int = 1000) -> None:
    """Reproduce the test trades, decompose them and run the benchmarks."""
    raw = ex.load_raw()
    with ex.settings(TF, HORIZON):
        df, data = ex.prepare(raw, TF)
        tr, va, te = ex.split3(data, HORIZON)
        model = ex.fit_model(MODEL, tr, va)
        thr, rmin, _ = ex.select_params(predict_probs(model, va[FEATURE_COLS]), va, df, ex.DYNAMIC_COST)
        sig = ex.make_signal(predict_probs(model, te[FEATURE_COLS]), te, thr, rmin)
        trades = ex.run_backtest(df, ex.frame(te, sig), ex.DYNAMIC_COST)
        rows = side_rows(df, trades, "strategy")

        index = pd.Index(df["time"])
        entries = index.get_indexer(trades["entry_time"]) - 1                 # signal-bar positions
        atr = te.set_index("time")["atr"].loc[df["time"].iloc[entries]].to_numpy()
        direction = trades["dir"].to_numpy()
        net, gross = outcomes(df, entries, atr), outcomes(df, entries, atr, gross=True)
        if not np.allclose(np.where(direction == 1, net[1], net[-1]), trades["pnl"]):
            raise RuntimeError("Independent simulation does not reproduce the strategy trades")

        # fixed rule, own entry sequence (one position at a time) over every test bar
        for side, name in ((1, "always_long"), (-1, "always_short")):
            t = ex.run_backtest(df, ex.frame(te, np.full(len(te), side)), ex.DYNAMIC_COST)
            rows += [r for r in side_rows(df, t, name) if r["side"] == "all"]
        # same entries as the strategy, direction forced
        for side, name in ((1, "long"), (-1, "short")):
            rows.append({"group": f"matched_entries_all_{name}", "side": name, "trades": len(entries),
                         "win_rate": (net[side] > 0).mean(), "gross_per_trade": gross[side].mean(),
                         "net_per_trade": net[side].mean(), "total_net": net[side].sum()})
        first, last = index.get_loc(te["time"].iloc[0]), index.get_loc(te["time"].iloc[-1]) + HORIZON
        rows.append(buy_and_hold(df, first, min(last, len(df) - 1)))

        for metric, pnl in (("net", net), ("gross", gross)):
            observed, null = permute(pnl, direction, n_perm, params.SEEDS["perm"])
            rows.append(permutation_row(metric, observed, null, direction))

    table = pd.DataFrame(rows)
    ex.RES_DIR.mkdir(exist_ok=True)
    table.to_csv(ex.RES_DIR / "directional_decomposition.csv", index=False)
    print(f"{MODEL} {TF}/{HORIZON}: thr={thr} rmin={rmin} | {len(trades)} test trades, "
          f"net per trade {trades['pnl'].mean():.3f}")
    print(table.dropna(axis=1, how="all").round(3).to_string(index=False))
    perm = table[table.group == "permutation_net"].iloc[0]
    passed = perm["observed"] > perm["null_p95"]
    print(f"\nPlan rule 4: net result {'is' if passed else 'is NOT'} above the 95th percentile of the permutations "
          f"({perm['observed']:.3f} vs {perm['null_p95']:.3f}; p = {perm['p_value']:.3f}).")


if __name__ == "__main__":
    main()
