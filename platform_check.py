"""Locate where LightGBM M15/12 results start to differ between two machines.

Usage (from the repository root): python platform_check.py [reference.json]
"""
import hashlib
import json
import math
import platform
import sys
import warnings

import numpy as np

import experiments as ex
from ensemble import fit_lgbm
from features import FEATURE_COLS

warnings.filterwarnings("ignore")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).hexdigest()[:16]


def main():
    raw = ex.load_raw()
    out = {"platform": platform.platform(), "python": sys.version.split()[0]}
    with ex.settings("M15", 12):
        _, data = ex.prepare(raw, "M15")
        tr, va, te = ex.split3(data, 12)
        X = data[FEATURE_COLS].to_numpy(float)
        out["labels"] = digest(data["label"])
        out["features_exact"] = digest(X)
        out["features_round10"] = digest(np.round(X, 10))
        out["column_sums"] = {c: math.fsum(X[:, i]) for i, c in enumerate(FEATURE_COLS)}
        lr = ex.fit_model("LogReg", tr, va).predict_proba(te[FEATURE_COLS])
        out["logreg_test_probs_round8"] = digest(np.round(lr, 8))
        for name, round_features in (("lgbm_seed0", False), ("lgbm_seed0_rounded_inputs", True)):
            a, b, c = (d.copy() for d in (tr, va, te))
            if round_features:
                for d in (a, b, c):
                    d[FEATURE_COLS] = np.round(d[FEATURE_COLS].to_numpy(float), 10)
            model = fit_lgbm(a, b, 0)
            P = model.predict_proba(c[FEATURE_COLS])
            trees = model.booster_.dump_model()["tree_info"]
            out[name] = {"best_iteration": int(model.best_iteration_),
                         "first_tree_threshold": trees[0]["tree_structure"]["threshold"],
                         "first_tree_feature": trees[0]["tree_structure"]["split_feature"],
                         "test_probs_round8": digest(np.round(P, 8)),
                         "mean_test_probs": [float(v) for v in P.mean(axis=0)]}
    name = "platform_check_" + platform.system() + ".json"
    with open(name, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            ref = json.load(f)
        for key in ref:
            if key == "column_sums":
                diff = {c: out[key][c] - ref[key][c] for c in ref[key] if out[key][c] != ref[key][c]}
                print(f"column_sums: {len(diff)} columns differ", {c: f"{v:.2e}" for c, v in diff.items()})
            elif key not in ("platform", "python"):
                print(f"{key}: {'same' if out[key] == ref[key] else 'DIFFERENT'}")
                if out[key] != ref[key] and isinstance(ref[key], dict):
                    print("   here     ", out[key], "\n   reference", ref[key])
    print("Saved", name)


if __name__ == "__main__":
    main()
