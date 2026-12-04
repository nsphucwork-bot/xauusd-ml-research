"""Signal rules and the live bar pipeline shared by research and live code (no MT5 import)."""
import contextlib
import io
import json

import joblib
import numpy as np
import pandas as pd

import config
import params
from clean import STEP_MIN, clean, resample
from features import build_features

MODEL_DIR = config.BASE_DIR / "models"
BOT_MODEL = "bot_model.joblib"        # written by export_model.py
BOT_META = "bot_model_meta.json"


def predict_probs(model, X) -> np.ndarray:
    """Return probabilities with columns ordered [-1, 0, +1] (sell, flat, buy)."""
    P = model.predict_proba(X)
    order = [list(model.classes_).index(k) for k in (0, 1, 2)]
    return P[:, order]


def probs_to_signal(P: np.ndarray, thr: float) -> np.ndarray:
    """Return +1/-1/0: a side needs probability >= thr and above the opposite side."""
    p_short, p_long = P[:, 0], P[:, 2]
    sig = np.zeros(len(P), dtype=int)
    sig[(p_long >= thr) & (p_long > p_short)] = 1
    sig[(p_short >= thr) & (p_short > p_long)] = -1
    return sig


def make_signal(P: np.ndarray, ds: pd.DataFrame, thr: float, rmin: float) -> np.ndarray:
    """Return signals from probabilities, dropping those whose barrier is below rmin x current cost."""
    sig = probs_to_signal(P, thr)
    barrier = params.SL_ATR * ds["atr"].values            # SL/TP distance in USD/oz
    # the filter uses the signal bar's spread, which is known at decision time
    c_now = np.maximum(ds["spread"].values.astype(float), params.SPREAD_FLOOR_POINTS) * params.POINT + params.SLIPPAGE_ROUND_TRIP
    sig[barrier / c_now < rmin] = 0
    return sig


def load_bundle():
    """Load the exported model and its metadata."""
    meta_path = MODEL_DIR / BOT_META
    if not meta_path.exists():
        raise SystemExit(f"{meta_path} not found. Run python export_model.py first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return joblib.load(MODEL_DIR / BOT_MODEL), meta


def apply_settings(meta: dict) -> None:
    """Set timeframe, horizon and barrier sizes to those of the exported model."""
    config.TIMEFRAME = meta["timeframe"]
    params.HORIZON_BARS, params.ATR_K = meta["horizon_bars"], meta["atr_k"]
    params.SL_ATR, params.TP_ATR = meta["sl_atr"], meta["tp_atr"]


def signal_log_path(meta: dict):
    """Return the signal log of this model's timeframe and horizon."""
    return config.LOG_DIR / f"signals_{meta['timeframe']}_{meta['horizon_bars']}.csv"


def live_bars(m5: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Return closed tf bars from M5 bars whose last row is still forming, built as in research."""
    closed = m5.iloc[:-1]
    with contextlib.redirect_stdout(io.StringIO()):   # silence clean()
        return clean(resample(closed, tf), drop_forming=False)


def m5_bars_needed(tf: str) -> int:
    """Return how many M5 bars give params.LIVE_BARS bars of timeframe tf, plus the forming bar."""
    per_bar = STEP_MIN[tf] // STEP_MIN["M5"]
    return (params.LIVE_BARS + 1) * per_bar + 1


def latest_signal(model, meta: dict, m5: pd.DataFrame) -> dict:
    """Return probabilities, filtered signal and ATR for the last complete bar; call apply_settings first."""
    df = live_bars(m5, meta["timeframe"])
    feats = build_features(df)
    X = feats.iloc[[-1]][meta["features"]].replace([np.inf, -np.inf], np.nan)
    if X.isna().any().any():
        raise RuntimeError("NaN feature on the latest bar, skipping")
    P = predict_probs(model, X)
    last = df.iloc[[-1]].assign(atr=feats["atr"].iloc[-1])
    sig = int(make_signal(P, last, meta["thr"], meta["rmin"])[0])
    return dict(bar_time_utc=df["time"].iloc[-1], close=float(df["close"].iloc[-1]),
                p_short=float(P[0, 0]), p_flat=float(P[0, 1]), p_long=float(P[0, 2]),
                signal=sig, atr=float(feats["atr"].iloc[-1]),
                spread_pts=float(df["spread"].iloc[-1]), thr=meta["thr"], rmin=meta["rmin"])


def bars_closed_since(entry_epoch, bar_open_epochs, tf_seconds: int, now_epoch) -> int:
    """Count fully closed bars from the bar containing the entry, counting that bar.

    Matches the backtest: entry at the open of bar p+1, time exit at the close of bar p+HORIZON_BARS, so a position is
    due when this count reaches HORIZON_BARS. Bars are counted from the list of bars that exist, so breaks do not add bars.
    A bar still forming (open + tf_seconds > now_epoch) is never counted. All times are server epoch seconds.
    """
    entry_bar = int(entry_epoch) - int(entry_epoch) % tf_seconds
    return sum(1 for t in bar_open_epochs if t >= entry_bar and t + tf_seconds <= now_epoch)
