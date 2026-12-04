import numpy as np
import pandas as pd

from ensemble import fit_ensemble
from features import FEATURE_COLS


def _data(n, seed):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLS))), columns=FEATURE_COLS)
    d["label"] = np.sign(d[FEATURE_COLS[0]] + rng.normal(size=n)).clip(-1, 1)
    d.loc[::3, "label"] = 0.0
    return d


def test_ensemble_is_deterministic_and_normalised():
    tr, va = _data(3000, 0), _data(800, 1)
    p1 = fit_ensemble(tr, va, seeds=[0, 1]).predict_proba(va[FEATURE_COLS])
    p2 = fit_ensemble(tr, va, seeds=[0, 1]).predict_proba(va[FEATURE_COLS])
    assert np.array_equal(p1, p2)
    assert np.allclose(p1.sum(axis=1), 1.0)
