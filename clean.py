"""Làm sạch dữ liệu thô từ MT5."""
import argparse
from datetime import datetime, timezone
import pandas as pd
import config
import params

STEP_MIN = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}


def load_raw() -> pd.DataFrame:
    path = config.DATA_DIR / f"{config.SYMBOL}_{config.TIMEFRAME}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path}. Hãy chạy python data.py (Ngày 1) trước.")
    return pd.read_parquet(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)
    df = df.copy()
    # 1) Đổi giờ server về UTC
    df["time"] = df["time"] - pd.Timedelta(hours=params.SERVER_UTC_OFFSET_HOURS)
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    # 2) Bỏ nến cuối: đó là nến ĐANG hình thành, chưa đóng
    df = df.iloc[:-1]
    # 3) Bỏ nến lỗi (giá <= 0, high < low, high/low không bao OHLC)
    oc_max = df[["open", "close"]].max(axis=1)
    oc_min = df[["open", "close"]].min(axis=1)
    bad = ((df[["open", "high", "low", "close"]] <= 0).any(axis=1)
           | (df["high"] < df["low"]) | (df["high"] < oc_max) | (df["low"] > oc_min))
    df = df[~bad].reset_index(drop=True)
    # 4) Đánh dấu khoảng trống thời gian (cuối tuần, nghỉ lễ, nghỉ phiên)
    # v2: chỉ coi là khoảng trống khi nghỉ >= GAP_MIN_HOURS (cuối tuần, lễ).
    # Nghỉ bảo trì ngắn (khoảng 1 giờ/ngày) KHÔNG bị đánh dấu, để cửa sổ nhãn được vắt qua.
    step = pd.Timedelta(minutes=STEP_MIN[config.TIMEFRAME])
    diff = df["time"].diff()
    df["gap_before"] = diff > max(step * 1.5, pd.Timedelta(hours=params.GAP_MIN_HOURS))
    n_short = int(((diff > step * 1.5) & ~df["gap_before"]).sum())
    print(f"[clean] {n0} -> {len(df)} nến | nến lỗi bỏ: {int(bad.sum())} | "
          f"khoảng trống (>= {params.GAP_MIN_HOURS}h): {int(df['gap_before'].sum())} | nghỉ ngắn được đi qua: {n_short}")
    print(f"[clean] từ {df['time'].iloc[0]} đến {df['time'].iloc[-1]} (UTC)")
    return df


def check_offset() -> None:
    """Chỉ chính xác khi thị trường đang mở (tick mới nhất là tick hiện tại)."""
    import MetaTrader5 as mt5
    import connector
    connector.connect()
    try:
        connector.ensure_symbol(config.SYMBOL)
        tick = mt5.symbol_info_tick(config.SYMBOL)
        server = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        diff = (server - now).total_seconds() / 3600
        print(f"Giờ server: {server} | Giờ UTC: {now} | Lệch ≈ {diff:.2f} giờ")
        print(f"=> Đặt SERVER_UTC_OFFSET_HOURS = {round(diff)} trong params.py")
    finally:
        connector.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-offset", action="store_true")
    args = ap.parse_args()
    if args.check_offset:
        check_offset()
    else:
        clean(load_raw())
