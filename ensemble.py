"""Seed-averaged LightGBM."""
import lightgbm as lgb
import numpy as np

import params
from features import FEATURE_COLS
from train import make_lgbm


def fit_lgbm(tr, va, seed, cols=FEATURE_COLS):
    """Fit one deterministic LightGBM model, early-stopped on validation."""
    model = make_lgbm(seed=seed)
    model.fit(tr[cols], (tr["label"] + 1).astype(int), eval_set=[(va[cols], (va["label"] + 1).astype(int))],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model


class SeedEnsemble:
    """Average the class probabilities of models that differ only in their seed."""

    def __init__(self, models):
        if any(list(m.classes_) != list(models[0].classes_) for m in models):
            raise ValueError("All ensemble members must share the same classes")
        self.models = list(models)
        self.classes_ = models[0].classes_

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    @property
    def feature_importances_(self):
        return np.mean([m.feature_importances_ for m in self.models], axis=0)


def fit_ensemble(tr, va, cols=FEATURE_COLS, seeds=None):
    """Fit one model per seed (default: params.SEEDS['ensemble']) and return their average."""
    seeds = params.SEEDS["ensemble"] if seeds is None else seeds
    return SeedEnsemble([fit_lgbm(tr, va, s, cols) for s in seeds])
