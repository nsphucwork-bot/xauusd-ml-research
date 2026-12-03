"""Tải dữ liệu lịch sử, lưu Parquet."""
import MetaTrader5 as mt5
import pandas as pd
import config
import connector

TF_MAP = {
    "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}


def to_df(rates) -> pd.DataFrame:
    df = pd.DataFrame(rates)
    # Lưu ý: đây là GIỜ SERVER của broker, chưa phải UTC (xử lý ở Ngày 2)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def download_history(symbol: str, timeframe: str, n_bars: int) -> pd.DataFrame:
    tf = TF_MAP[timeframe]
    n = n_bars
    while n >= 1000:
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, n)
        if rates is not None and len(rates) > 0:
            return to_df(rates)
        print(f"Tải {n} nến thất bại ({mt5.last_error()}), thử {n // 2}...")
        n //= 2
    raise RuntimeError("Không tải được dữ liệu. Mở chart XAUUSD trong MT5 và cuộn về quá khứ để nạp dữ liệu.")


def check_quality(df: pd.DataFrame, timeframe: str) -> None:
    step = pd.Timedelta(minutes={"M1": 1, "M5": 5, "M15": 15, "M30": 30,
                                 "H1": 60, "H4": 240, "D1": 1440}[timeframe])
    gaps = df["time"].diff().dropna()
    big = gaps[gaps > step * 1.5]
    print(f"Số nến: {len(df)} | Từ {df['time'].iloc[0]} đến {df['time'].iloc[-1]}")
    print(f"Số khoảng trống > 1 nến: {len(big)} (đa số là cuối tuần/nghỉ lễ)")
    print(f"Timestamp trùng: {df['time'].duplicated().sum()} | NaN: {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    config.DATA_DIR.mkdir(exist_ok=True)
    connector.connect()
    try:
        connector.ensure_symbol(config.SYMBOL)
        df = download_history(config.SYMBOL, config.TIMEFRAME, config.N_BARS)
        check_quality(df, config.TIMEFRAME)
        path = config.DATA_DIR / f"{config.SYMBOL}_{config.TIMEFRAME}.parquet"
        df.to_parquet(path, index=False)
        print(f"Đã lưu: {path}")
    finally:
        connector.shutdown()
