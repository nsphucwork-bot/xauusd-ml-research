"""Tạo feature. HÀM NÀY DÙNG CHUNG cho huấn luyện (train) và chạy live.
Quy tắc: feature tại nến t chỉ dùng dữ liệu từ nến t trở về trước.
Khi chạy live hãy đưa vào >= 1000 nến gần nhất để các chỉ báo EMA ổn định."""
import numpy as np
import pandas as pd


def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"],
                    (df["high"] - pc).abs(),
                    (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn)


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


FEATURE_COLS = [
    "ret_1", "ret_3", "ret_6", "ret_12", "ret_24", "ret_48",
    "atr_pct", "vol_20", "vol_ratio",
    "ema10_dist", "ema20_dist", "ema50_dist", "ema10_20",
    "rsi_14", "macd", "macd_hist",
    "bb_pctb", "bb_width",
    "tickvol_ratio",
    "body", "upper_wick", "lower_wick", "range_atr",
    "hour_sin", "hour_cos", "dow", "session",
    "spread_pts",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """df cần cột: time (UTC), open, high, low, close, tick_volume, (spread)."""
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["tick_volume"]
    atr = _atr(df, 14)
    f = pd.DataFrame(index=df.index)

    logc = np.log(c)
    for n in (1, 3, 6, 12, 24, 48):
        f[f"ret_{n}"] = logc.diff(n)

    f["atr_pct"] = atr / c
    f["vol_20"] = f["ret_1"].rolling(20).std()
    f["vol_ratio"] = f["vol_20"] / f["ret_1"].rolling(100).std()

    ema10, ema20, ema50 = _ema(c, 10), _ema(c, 20), _ema(c, 50)
    f["ema10_dist"] = (c - ema10) / atr
    f["ema20_dist"] = (c - ema20) / atr
    f["ema50_dist"] = (c - ema50) / atr
    f["ema10_20"] = (ema10 - ema20) / atr

    f["rsi_14"] = _rsi(c, 14)
    macd = _ema(c, 12) - _ema(c, 26)
    signal = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    f["macd"] = macd / atr
    f["macd_hist"] = (macd - signal) / atr

    ma, sd = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pctb"] = (c - (ma - 2 * sd)) / (4 * sd)
    f["bb_width"] = 4 * sd / ma

    f["tickvol_ratio"] = v / v.rolling(20).mean()

    f["body"] = (c - o) / atr
    f["upper_wick"] = (h - pd.concat([o, c], axis=1).max(axis=1)) / atr
    f["lower_wick"] = (pd.concat([o, c], axis=1).min(axis=1) - l) / atr
    f["range_atr"] = (h - l) / atr

    t = pd.to_datetime(df["time"])
    hour = t.dt.hour + t.dt.minute / 60
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["dow"] = t.dt.dayofweek
    # Phiên (UTC): 0=Á (0-7h), 1=Âu (7-13h), 2=Mỹ (13-21h), 3=cuối ngày (21-24h)
    f["session"] = np.select([t.dt.hour < 7, t.dt.hour < 13, t.dt.hour < 21], [0, 1, 2], 3)

    f["spread_pts"] = df["spread"] if "spread" in df.columns else np.nan

    f["atr"] = atr   # KHÔNG phải feature; dùng để tạo nhãn / SL-TP
    return f
