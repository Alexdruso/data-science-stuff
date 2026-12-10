"""PR-10: fold-honest generative pseudo-label student (see CLAUDE.md PR-10).

    python src/real_pseudo.py [--folds 1 2 3 4 5]
Writes results/_pseudo_{student,control}/f{k}_val.npy (+ f{k}_test.npy for the student).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from baseline import LGBM_PARAMS
from features import build_features

from data_science_stuff.kaggle.cv import fold_assignment

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
ap.add_argument("--teacher", default="_clm_first_ep8_first")
a = ap.parse_args()
root = Path(__file__).resolve().parent.parent
R = root / "results"
T = "attrition"
tr = build_features(pl.read_csv(root / "data" / "train.csv")).to_pandas()
te = build_features(pl.read_csv(root / "data" / "test.csv")).to_pandas()
cols = [c for c in tr.columns if c not in ("id", T)]
for c in cols:
    if tr[c].dtype == object:
        cat = pd.CategoricalDtype(sorted(set(tr[c]) | set(te[c])))
        tr[c], te[c] = tr[c].astype(cat), te[c].astype(cat)
y = tr[T].to_numpy()
f = fold_assignment(y)
P = {**LGBM_PARAMS, "verbose": -1, "device_type": "cpu", "n_jobs": 11}
rng = np.random.default_rng(0)
for k in a.folds:
    tri, va = np.where(f != k)[0], np.where(f == k)[0]
    perm = rng.permutation(tri)
    inner, fit_i = perm[: len(perm) // 10], perm[len(perm) // 10:]
    lo = np.load(R / a.teacher / f"f{k}_test.npy")
    p = 1 / (1 + np.exp(-lo))
    Xf, Xi, Xv = tr.iloc[fit_i][cols], tr.iloc[inner][cols], tr.iloc[va][cols]
    out = {}
    for arm in ("control", "student"):
        if arm == "student":
            X = pd.concat([Xf, te[cols], te[cols]], ignore_index=True)
            yy = np.r_[y[fit_i], np.ones(len(te), int), np.zeros(len(te), int)]
            w = np.r_[np.ones(len(fit_i)), p, 1 - p]
        else:
            X, yy, w = Xf, y[fit_i], None
        m = LGBMClassifier(**P).fit(X, yy, sample_weight=w, eval_set=[(Xi, y[inner])],
                                    callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
        v = m.predict_proba(Xv)[:, 1]
        d = R / f"_pseudo_{arm}"
        d.mkdir(exist_ok=True)
        np.save(d / f"f{k}_val.npy", v)
        np.save(d / f"f{k}_test.npy", m.predict_proba(te[cols])[:, 1])
        out[arm] = roc_auc_score(y[va], v)
    print(f"fold {k}: teacher test p mean {p.mean():.4f}  control {out['control']:.5f}  student {out['student']:.5f}  "
          f"delta {out['student'] - out['control']:+.5f}", flush=True)
