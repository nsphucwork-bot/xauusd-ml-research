"""Hàm dùng chung cho backtest (Ngày 3) và chạy live (Ngày 4): đảm bảo cùng một logic."""
import json
import joblib
import numpy as np
import config

MODEL_DIR = config.BASE_DIR / "models"


def predict_probs(model, X) -> np.ndarray:
    """Trả về ma trận xác suất, cột theo thứ tự [-1, 0, +1] (= [bán, đứng ngoài, mua])."""
    P = model.predict_proba(X)
    order = [list(model.classes_).index(k) for k in (0, 1, 2)]
    return P[:, order]


def probs_to_signal(P: np.ndarray, thr: float) -> np.ndarray:
    """+1 = mua, -1 = bán, 0 = đứng ngoài. Cần xác suất >= thr và lớn hơn phía đối diện."""
    p_short, p_long = P[:, 0], P[:, 2]
    sig = np.zeros(len(P), dtype=int)
    sig[(p_long >= thr) & (p_long > p_short)] = 1
    sig[(p_short >= thr) & (p_short > p_long)] = -1
    return sig


def load_bundle():
    meta = json.loads((MODEL_DIR / "model_meta.json").read_text(encoding="utf-8"))
    model = joblib.load(MODEL_DIR / "lgbm_model.joblib")
    return model, meta
