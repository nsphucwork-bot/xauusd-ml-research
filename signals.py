"""Probability-to-signal helpers shared by research and live code."""
import json
import joblib
import numpy as np
import config

MODEL_DIR = config.BASE_DIR / "models"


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


def load_bundle():
    """Load the saved model and its metadata."""
    meta = json.loads((MODEL_DIR / "model_meta.json").read_text(encoding="utf-8"))
    model = joblib.load(MODEL_DIR / "lgbm_model.joblib")
    return model, meta
