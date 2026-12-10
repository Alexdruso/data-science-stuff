"""Does pseudo-labelled extra data help? Measured in the sim world (exact Bayes known), fold 1.

  T : LGBM on the labelled training folds (teacher)
  P : LGBM on training folds + 300k extra rows soft-labelled by T (each extra row twice: y=1 weight p, y=0 weight 1-p)
  O : LGBM on training folds + the same 300k rows with their TRUE labels (what genuinely more data gives)
    python src/sim_pseudo.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from baseline import LGBM_PARAMS

root = Path(__file__).resolve().parent.parent
tr = pd.read_csv(root / "data" / "train.csv", nrows=5)
cols = [c for c in tr.columns if c not in ("id", "attrition")]
cats = [c for c in cols if tr[c].dtype == object or tr[c].dtype == bool]


def frame(codes):
    X = pd.DataFrame(codes, columns=cols)
    for c in cats:
        X[c] = pd.Categorical(X[c], categories=range(int(codes[:, cols.index(c)].max()) + 50))
    return X


D, E = root / "data" / "sim_aot", root / "data" / "sim_aot_extra"
X, y, bay = frame(np.load(D / "codes.npy")), np.load(D / "y.npy"), np.load(D / "bayes.npy")
Xe, ye = frame(np.load(E / "codes.npy")), np.load(E / "y.npy")
a, b = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)))
P = {**LGBM_PARAMS, "verbose": -1, "device_type": "cpu", "n_jobs": 10}


def fit(Xf, yf, w=None):
    m = LGBMClassifier(**P).fit(Xf, yf, sample_weight=w, eval_set=[(X.iloc[b], y[b])],
                                callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    return m


print(f"fold 1 Bayes {roc_auc_score(y[b], bay[b]):.5f}", flush=True)
T = fit(X.iloc[a], y[a])
pt = T.predict_proba(X.iloc[b])[:, 1]
print(f"T teacher (labels only)        {roc_auc_score(y[b], pt):.5f}", flush=True)
pe = T.predict_proba(Xe)[:, 1]
Xp = pd.concat([X.iloc[a], Xe, Xe], ignore_index=True)
yp = np.r_[y[a], np.ones(len(Xe), int), np.zeros(len(Xe), int)]
wp = np.r_[np.ones(len(a)), pe, 1 - pe]
pp = fit(Xp, yp, wp).predict_proba(X.iloc[b])[:, 1]
print(f"P + 300k pseudo-labelled (soft) {roc_auc_score(y[b], pp):.5f}", flush=True)
po = fit(pd.concat([X.iloc[a], Xe], ignore_index=True), np.r_[y[a], ye]).predict_proba(X.iloc[b])[:, 1]
print(f"O + 300k TRUE labels            {roc_auc_score(y[b], po):.5f}", flush=True)
z = lambda v: (np.log(v / (1 - v)) - np.log(v / (1 - v)).mean()) / np.log(v / (1 - v)).std()
print(f"T+P average                     {roc_auc_score(y[b], z(pt) + z(pp)):.5f}", flush=True)
