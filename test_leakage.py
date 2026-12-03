"""Kiểm tra rò rỉ dữ liệu: feature tại nến t phải KHÔNG đổi khi ta cắt bỏ toàn bộ dữ liệu sau t."""
import numpy as np
from clean import load_raw, clean
from features import build_features, FEATURE_COLS


def main(n_checks: int = 25) -> None:
    df = clean(load_raw())
    full = build_features(df)
    rng = np.random.default_rng(0)
    idx = rng.integers(300, len(df) - 1, n_checks)
    bad = 0
    for t in idx:
        part = build_features(df.iloc[: t + 1])
        a = part.iloc[-1][FEATURE_COLS].astype(float).values
        b = full.iloc[t][FEATURE_COLS].astype(float).values
        if not np.allclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-12):
            bad += 1
            diff = [FEATURE_COLS[i] for i in range(len(a)) if not np.isclose(a[i], b[i], equal_nan=True)]
            print(f"RÒ RỈ tại nến {t}: {diff}")
    print("KẾT QUẢ: OK, không phát hiện rò rỉ" if bad == 0 else f"KẾT QUẢ: {bad}/{n_checks} lần phát hiện rò rỉ!")


if __name__ == "__main__":
    main()
