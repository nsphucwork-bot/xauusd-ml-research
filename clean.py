"""Cleaning of raw MT5 bars."""
import argparse
from datetime import datetime, timezone
import pandas as pd
import config
import params

STEP_MIN = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}
RULE = {"M15": "15min", "H1": "1h"}            # M5 is the raw data
EXPECTED_BARS = {"M15": 3, "H1": 12}           # M5 bars required in a complete resampled bar


def load_raw() -> pd.DataFrame:
    """Load the raw export for the configured symbol and timeframe."""
    path = config.DATA_DIR / f"{config.SYMBOL}_{config.TIMEFRAME}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run python data.py first.")
    return pd.read_parquet(path)


def resample(raw: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Resample M5 bars to tf, keeping only bars with the full count of M5 sub-bars."""
    if tf == "M5":
        return raw
    g = raw.set_index("time").resample(RULE[tf], label="left", closed="left")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "tick_volume": g["tick_volume"].sum(),
                        "spread": g["spread"].mean(), "real_volume": g["real_volume"].sum(),
                        "bar_count": g["open"].count()})
    out = out[out["bar_count"] == EXPECTED_BARS[tf]]
    return out.drop(columns="bar_count").reset_index()


def clean(df: pd.DataFrame, drop_forming: bool = True) -> pd.DataFrame:
    """Return UTC, de-duplicated, valid bars with a gap_before flag; drop_forming removes the last bar."""
    n0 = len(df)
    df = df.copy()
    df["time"] = df["time"] - pd.Timedelta(hours=params.SERVER_UTC_OFFSET_HOURS)
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    if drop_forming:                  # the last downloaded bar is still forming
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
