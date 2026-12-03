"""Pipeline Ngày 2: dữ liệu thô -> làm sạch -> feature -> nhãn -> chia train/val/test theo thời gian."""
import json
import pandas as pd
import config
import params
from clean import load_raw, clean
from features import build_features, FEATURE_COLS
from labels import make_labels


def main() -> None:
    df = clean(load_raw())
    feats = build_features(df)
    lab = make_labels(df, feats["atr"])

    base_cols = [c for c in ["time", "open", "high", "low", "close", "tick_volume", "spread"] if c in df.columns]
    data = pd.concat([df[base_cols], feats, lab, df[["gap_before"]]], axis=1)

    before = len(data)
    need = [c for c in FEATURE_COLS if c != "spread_pts" or "spread" in df.columns]
    data = data.dropna(subset=need + ["label", "atr"])
    data = data.reset_index(drop=True)
    print(f"[dataset] {before} -> {len(data)} dòng sau khi bỏ NaN và nhãn không hợp lệ")

    # Chia THEO THỜI GIAN, chừa khoảng đệm (purge) = HORIZON_BARS để nhãn không "nhìn" sang tập sau
    n, purge = len(data), params.HORIZON_BARS
    i1 = int(n * params.TRAIN_FRAC)
    i2 = int(n * (params.TRAIN_FRAC + params.VAL_FRAC))
    splits = {"train": data.iloc[: i1 - purge],
              "val": data.iloc[i1: i2 - purge],
              "test": data.iloc[i2:]}

    config.DATA_DIR.mkdir(exist_ok=True)
    for name, part in splits.items():
        path = config.DATA_DIR / f"dataset_{config.SYMBOL}_{config.TIMEFRAME}_{name}.parquet"
        part.to_parquet(path, index=False)
        dist = part["label"].value_counts(normalize=True).reindex([-1.0, 0.0, 1.0]).fillna(0).round(3)
        print(f"[{name:5}] {len(part):>7} dòng | {part['time'].iloc[0]} -> {part['time'].iloc[-1]} | "
              f"nhãn -1/0/+1 = {dist[-1.0]}/{dist[0.0]}/{dist[1.0]}")

    meta = {"symbol": config.SYMBOL, "timeframe": config.TIMEFRAME, "features": FEATURE_COLS,
            "horizon_bars": params.HORIZON_BARS, "atr_k": params.ATR_K,
            "server_utc_offset_hours": params.SERVER_UTC_OFFSET_HOURS}
    (config.DATA_DIR / "dataset_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[dataset] đã lưu dataset_meta.json")


if __name__ == "__main__":
    main()
