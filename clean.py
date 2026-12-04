"""Cleaning of raw MT5 bars."""
import argparse
from datetime import datetime, timezone
import pandas as pd
import config
import params

STEP_MIN = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}


def load_raw() -> pd.DataFrame:
    """Load the raw export for the configured symbol and timeframe."""
    path = config.DATA_DIR / f"{config.SYMBOL}_{config.TIMEFRAME}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python data.py first.")
    return pd.read_parquet(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return UTC, de-duplicated, valid closed bars with a gap_before flag."""
    n0 = len(df)
    df = df.copy()
    df["time"] = df["time"] - pd.Timedelta(hours=params.SERVER_UTC_OFFSET_HOURS)
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    # the last bar is still forming
    df = df.iloc[:-1]
    oc_max = df[["open", "close"]].max(axis=1)
    oc_min = df[["open", "close"]].min(axis=1)
    bad = ((df[["open", "high", "low", "close"]] <= 0).any(axis=1)
           | (df["high"] < df["low"]) | (df["high"] < oc_max) | (df["low"] > oc_min))
    df = df[~bad].reset_index(drop=True)
    # short maintenance breaks are not flagged, so label and holding windows may cross them
    step = pd.Timedelta(minutes=STEP_MIN[config.TIMEFRAME])
    diff = df["time"].diff()
    df["gap_before"] = diff > max(step * 1.5, pd.Timedelta(hours=params.GAP_MIN_HOURS))
    n_short = int(((diff > step * 1.5) & ~df["gap_before"]).sum())
    print(f"[clean] {n0} -> {len(df)} bars | invalid dropped: {int(bad.sum())} | "
          f"gaps (>= {params.GAP_MIN_HOURS}h): {int(df['gap_before'].sum())} | short breaks crossed: {n_short}")
    print(f"[clean] from {df['time'].iloc[0]} to {df['time'].iloc[-1]} (UTC)")
    return df


def check_offset() -> None:
    """Estimate the server-UTC offset; only valid while the market is open."""
    import MetaTrader5 as mt5
    import connector
    connector.connect()
    try:
        connector.ensure_symbol(config.SYMBOL)
        tick = mt5.symbol_info_tick(config.SYMBOL)
        server = datetime.fromtimestamp(tick.time, tz=timezone.utc).replace(tzinfo=None)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        diff = (server - now).total_seconds() / 3600
        print(f"Server time: {server} | UTC: {now} | offset = {diff:.2f} hours")
        print(f"=> set SERVER_UTC_OFFSET_HOURS = {round(diff)} in params.py")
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
