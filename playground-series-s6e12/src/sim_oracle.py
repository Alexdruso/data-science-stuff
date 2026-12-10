"""Sim diagnostics, fold 1: (a) LGBM regressing the exact Bayes log-odds (noise-free target) -> is the gap
function-class bias or label-noise estimation error? (b) LGBM on 50% of the labelled rows -> data slope.
    python src/sim_oracle.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping, log_evaluation
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from baseline import LGBM_PARAMS

root = Path(__file__).resolve().parent.parent
D = root / "data" / "sim_aot"
codes, y, bay = np.load(D / "codes.npy"), np.load(D / "y.npy"), np.load(D / "bayes.npy")
tr = pd.read_csv(root / "data" / "train.csv", nrows=5)
cols = [c for c in tr.columns if c not in ("id", "attrition")]
X = pd.DataFrame(codes, columns=cols)
for c in cols:
    if tr[c].dtype == object or tr[c].dtype == bool:
        X[c] = X[c].astype("category")
a, b = next(iter(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)))
P = {**LGBM_PARAMS, "verbose": -1, "device_type": "cpu", "n_jobs": 8}
oof = np.load(D / "oof_lgbm.npy")
print(f"fold 1: Bayes {roc_auc_score(y[b], bay[b]):.5f}  LGBM(labels) {roc_auc_score(y[b], oof[b]):.5f}  "
      f"corr(LGBM logit, Bayes) {np.corrcoef(np.log(oof[b] / (1 - oof[b])), bay[b])[0, 1]:.4f}", flush=True)
R = {k: v for k, v in P.items() if k not in ("objective", "metric")}
m = LGBMRegressor(**{**R, "objective": "regression", "metric": "l2"})
m.fit(X.iloc[a], bay[a], eval_set=[(X.iloc[b], bay[b])], callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
p = m.predict(X.iloc[b])
print(f"(a) LGBM regressing Bayes LLR: AUC vs y {roc_auc_score(y[b], p):.5f}  corr with Bayes {np.corrcoef(p, bay[b])[0, 1]:.4f}"
      f"  trees {m.best_iteration_}", flush=True)
rng = np.random.default_rng(0)
h = rng.permutation(a)[: len(a) // 2]
m2 = LGBMClassifier(**P)
m2.fit(X.iloc[h], y[h], eval_set=[(X.iloc[b], y[b])], callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
print(f"(b) LGBM on 50% labelled rows: {roc_auc_score(y[b], m2.predict_proba(X.iloc[b])[:, 1]):.5f}", flush=True)
