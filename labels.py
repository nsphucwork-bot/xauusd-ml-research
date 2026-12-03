"""Tạo nhãn: giá sau N nến tăng/giảm vượt ngưỡng k*ATR.
Vào lệnh giả định tại GIÁ MỞ CỦA NẾN KẾ TIẾP (sau khi tín hiệu ở nến t đóng),
thoát tại GIÁ ĐÓNG của nến t+N.  Nhãn: +1 = tăng mạnh, -1 = giảm mạnh, 0 = đi ngang."""
import numpy as np
import pandas as pd
import params


def make_labels(df: pd.DataFrame, atr: pd.Series) -> pd.DataFrame:
    n = params.HORIZON_BARS
    entry = df["open"].shift(-1)
    exit_ = df["close"].shift(-n)
    fwd = exit_ - entry
    thr = params.ATR_K * atr

    label = pd.Series(np.where(fwd > thr, 1.0, np.where(fwd < -thr, -1.0, 0.0)), index=df.index)

    # Loại nhãn không hợp lệ: thiếu dữ liệu tương lai, hoặc khoảng giữ lệnh vắt qua cuối tuần/khoảng trống
    gaps = df["gap_before"].astype(float)
    window_sum = gaps.iloc[::-1].rolling(n, min_periods=n).sum().iloc[::-1]  # tổng gap ở hàng t..t+n-1
    crossed = window_sum.shift(-1) > 0                                         # hàng t+1..t+n
    invalid = fwd.isna() | thr.isna() | crossed | window_sum.shift(-1).isna()
    label[invalid] = np.nan

    return pd.DataFrame({"label": label, "fwd": fwd.where(~invalid)}, index=df.index)
