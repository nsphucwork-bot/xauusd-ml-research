"""Fixed-horizon labels: +1/-1/0 as close(t+n) - open(t+1) exceeds +/- ATR_K x ATR or neither."""
import numpy as np
import pandas as pd
import params


def make_labels(df: pd.DataFrame, atr: pd.Series) -> pd.DataFrame:
    """Return label and forward move; NaN where the window is incomplete or crosses a gap."""
    n = params.HORIZON_BARS
    entry = df["open"].shift(-1)
    exit_ = df["close"].shift(-n)
    fwd = exit_ - entry
    thr = params.ATR_K * atr

    label = pd.Series(np.where(fwd > thr, 1.0, np.where(fwd < -thr, -1.0, 0.0)), index=df.index)

    gaps = df["gap_before"].astype(float)
    window_sum = gaps.iloc[::-1].rolling(n, min_periods=n).sum().iloc[::-1]  # gaps in rows t..t+n-1
    crossed = window_sum.shift(-1) > 0                                         # rows t+1..t+n
    invalid = fwd.isna() | thr.isna() | crossed | window_sum.shift(-1).isna()
    label[invalid] = np.nan

    return pd.DataFrame({"label": label, "fwd": fwd.where(~invalid)}, index=df.index)
