"""Download bar history from MT5 to Parquet (timestamps are broker server time)."""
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
    """Convert MT5 rates to a de-duplicated, time-sorted frame."""
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def download_history(symbol: str, timeframe: str, n_bars: int) -> pd.DataFrame:
    """Download up to n_bars, halving the request until the broker accepts it."""
    tf = TF_MAP[timeframe]
    n = n_bars
    while n >= 1000:
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, n)
        if rates is not None and len(rates) > 0:
            return to_df(rates)
        print(f"Download of {n} bars failed ({mt5.last_error()}), trying {n // 2}...")
        n //= 2
    raise RuntimeError("Download failed. Open a gold chart in MT5 and scroll back to load history.")


def check_quality(df: pd.DataFrame, timeframe: str) -> None:
    """Print row count, gaps, duplicates and missing values."""
    step = pd.Timedelta(minutes={"M1": 1, "M5": 5, "M15": 15, "M30": 30,
                                 "H1": 60, "H4": 240, "D1": 1440}[timeframe])
    gaps = df["time"].diff().dropna()
    big = gaps[gaps > step * 1.5]
    print(f"Bars: {len(df)} | from {df['time'].iloc[0]} to {df['time'].iloc[-1]}")
    print(f"Gaps longer than one bar: {len(big)} (mostly weekends and holidays)")
    print(f"Duplicate timestamps: {df['time'].duplicated().sum()} | NaN: {int(df.isna().sum().sum())}")


if __name__ == "__main__":
    path = config.DATA_DIR / f"{config.SYMBOL}_{config.TIMEFRAME}.parquet"
    if (config.BASE_DIR / "holdout_v2" / "lock.json").exists() and path.exists():
        raise SystemExit("A holdout is locked and this would overwrite the original export. "
                         "Use: python evaluate_holdout.py export")
    config.DATA_DIR.mkdir(exist_ok=True)
    connector.connect()
    try:
        connector.ensure_symbol(config.SYMBOL)
        df = download_history(config.SYMBOL, config.TIMEFRAME, config.N_BARS)
        check_quality(df, config.TIMEFRAME)
        df.to_parquet(path, index=False)
        print(f"Saved: {path}")
    finally:
        connector.shutdown()
