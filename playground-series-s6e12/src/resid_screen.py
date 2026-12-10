"""Screen: label-free OLS residuals of the 'derived' columns (burnout, work-life balance) as extra LGBM inputs, fold 1.
Residual = col - OLS(col | all other columns, one-hot cats), fit on train+test features (no labels).
    python src/resid_screen.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from baseline import LGBM_PARAMS
from features import build_features

from data_science_stuff.kaggle.cv import fold_assignment

D = Path(__file__).resolve().parent.parent / "data"
T = "attrition"
tr = build_features(pl.read_csv(D / "train.csv")).to_pandas()
te = build_features(pl.read_csv(D / "test.csv")).to_pandas()
cols = [c for c in tr.columns if c not in ("id", T)]
cats = [c for c in cols if tr[c].dtype == object]
allx = pd.concat([tr[cols], te[cols]], ignore_index=True)
oh = pd.get_dummies(allx, columns=cats, dtype=float)
for tgt in ["burnout_score", "work_life_balance_score"]:
    Z = oh.drop(columns=[tgt])
    r = allx[tgt].to_numpy() - LinearRegression().fit(Z, allx[tgt]).predict(Z)
    tr[f"res_{tgt}"] = r[: len(tr)]
    print(tgt, "R2", round(1 - r.var() / allx[tgt].var(), 3), flush=True)
y = tr[T].to_numpy()
f = fold_assignment(y)
X = tr[cols + ["res_burnout_score", "res_work_life_balance_score"]].copy()
for c in cats:
    X[c] = X[c].astype("category")
a, b = np.where(f != 1)[0], np.where(f == 1)[0]
P = {**LGBM_PARAMS, "verbose": -1, "device_type": "cpu", "n_jobs": 10}
for name, use in [("raw", cols), ("raw+resid", list(X.columns))]:
    m = LGBMClassifier(**P).fit(X.iloc[a][use], y[a], eval_set=[(X.iloc[b][use], y[b])],
                                callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    p = m.predict_proba(X.iloc[b][use])[:, 1]
    print(name, f"fold 1 AUC {roc_auc_score(y[b], p):.5f}", flush=True)
    np.save(Path(__file__).resolve().parent.parent / "results" / f"resid_{name.replace('+', '_')}_f1.npy", p)
