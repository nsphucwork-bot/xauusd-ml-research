"""Backtest đơn giản có chi phí. Mỗi lần chỉ giữ 1 lệnh.
Tín hiệu ở nến t -> vào lệnh ở GIÁ MỞ nến t+1 -> thoát khi chạm SL/TP hoặc sau HORIZON_BARS nến.
Nếu SL và TP cùng nằm trong một nến, giả định SL chạm trước (thận trọng)."""
import numpy as np
import pandas as pd
import params

TRADE_COLS = ["entry_time", "exit_time", "dir", "entry", "exit", "pnl", "reason", "cost"]


def run_backtest(df: pd.DataFrame, sig: pd.DataFrame, cost) -> pd.DataFrame:
    """df: dữ liệu đã clean (toàn bộ). sig: DataFrame có cột time, signal (-1/0/1), atr.
    cost: số (USD/oz mỗi lệnh, cố định) HOẶC None = chi phí ĐỘNG theo spread thực của từng nến (v2):
      nến MT5 tính theo giá Bid, nên lệnh MUA trả spread của nến vào lệnh (mua ở Ask),
      lệnh BÁN trả spread của nến thoát lệnh (đóng ở Ask); cộng trượt giá cố định SLIPPAGE_PRICE.
    Cột 'cost' của kết quả là chi phí đã trừ cho từng lệnh."""
    n_h = params.HORIZON_BARS
    dynamic = cost is None
    if dynamic:
        if "spread" not in df.columns:
            raise ValueError("Chi phí động cần cột spread trong dữ liệu")
        sp = np.maximum(df["spread"].values.astype(float), params.SPREAD_FLOOR_POINTS) * params.POINT
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    gap = df["gap_before"].values
    times = df["time"].values
    idx = pd.Index(df["time"]).get_indexer(sig["time"])
    trades, next_free = [], 0
    for p, s, a in zip(idx, sig["signal"].values, sig["atr"].values):
        if s == 0 or p < 0 or p < next_free:
            continue
        end = p + n_h
        if end >= len(df) or gap[p + 1: end + 1].any():
            continue
        entry = o[p + 1]
        sl, tp = params.SL_ATR * a, params.TP_ATR * a
        exit_price, exit_i, reason = c[end], end, "time"
        for j in range(p + 1, end + 1):
            if s == 1:
                if l[j] <= entry - sl:
                    exit_price, exit_i, reason = min(entry - sl, o[j]), j, "SL"
                    break
                if h[j] >= entry + tp:
                    exit_price, exit_i, reason = max(entry + tp, o[j]), j, "TP"
                    break
            else:
                if h[j] >= entry + sl:
                    exit_price, exit_i, reason = max(entry + sl, o[j]), j, "SL"
                    break
                if l[j] <= entry - tp:
                    exit_price, exit_i, reason = min(entry - tp, o[j]), j, "TP"
                    break
        c_trade = (sp[p + 1] if s == 1 else sp[exit_i]) + params.SLIPPAGE_PRICE if dynamic else cost
        pnl = s * (exit_price - entry) - c_trade
        trades.append((times[p + 1], times[exit_i], int(s), entry, exit_price, pnl, reason, c_trade))
        next_free = exit_i
    out = pd.DataFrame(trades, columns=TRADE_COLS)
    out["entry_time"] = pd.to_datetime(out["entry_time"])
    out["exit_time"] = pd.to_datetime(out["exit_time"])
    return out


def metrics(trades: pd.DataFrame) -> dict:
    """Đơn vị tiền: USD trên 1 oz (giá vàng). Nhân với khối lượng thực tế nếu muốn ra USD."""
    if len(trades) == 0:
        return dict(trades=0, win_rate=np.nan, profit_factor=np.nan, avg_pnl=np.nan,
                    total_net=0.0, max_dd=0.0, sharpe_d=np.nan)
    pnl = trades["pnl"]
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    equity = pnl.cumsum()
    daily = pnl.groupby(trades["exit_time"].dt.floor("D")).sum()
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0.0)
    sharpe = daily.mean() / daily.std() * np.sqrt(365) if daily.std() > 0 else np.nan
    return dict(trades=len(trades), win_rate=(pnl > 0).mean(),
                profit_factor=wins / losses if losses > 0 else np.inf,
                avg_pnl=pnl.mean(), total_net=pnl.sum(),
                max_dd=(equity.cummax() - equity).max(), sharpe_d=sharpe)
