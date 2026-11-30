"""S20-5: derived-column residual features fit on the original rows (leak-free) + shallow XGB, community split.

    python src/resid_leg.py resid_xgb|raw_xgb
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from features import BOOL_COLS, CAT_COLS, NUM_COLS, TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment

arm = sys.argv[1]
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None)).to_pandas()
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None)).to_pandas()
orig = pd.read_csv(D / "orig" / "credit_card_fraud_2026.csv")
y = tr[TARGET].values.astype(int)
folds = fold_assignment(y)
n = len(tr)
al = pd.concat([tr, te], ignore_index=True)
X = al[NUM_COLS + BOOL_COLS].astype(float).copy()
for c in CAT_COLS:
    X[c] = al[c].astype("category").cat.codes
if arm == "resid_xgb":
    F = ["txn_count_last_24h", "hours_since_last_txn"]
    f = HistGradientBoostingRegressor(max_iter=200, max_depth=4, random_state=0).fit(orig[F], orig.velocity_score)
    X["pv"] = f.predict(al[F])
    X["rv"] = al.velocity_score - X["pv"]
    g = orig.groupby("merchant_category").merchant_risk_score.mean()
    X["mc"] = al.merchant_category.astype(str).map(g).astype(float)
    X["rm"] = al.merchant_risk_score - X["mc"]
P = {"max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 1024,
     "objective": "binary:logistic", "eval_metric": "auc", "nthread": 4, "tree_method": "hist", "seed": 42}
Xa = X.values
dte = xgb.DMatrix(Xa[n:])
oof, test = np.zeros(n), np.zeros(len(te))
for k in range(1, 6):
    t0 = time.time()
    a, b = np.where(folds != k)[0], np.where(folds == k)[0]
    bst = xgb.train(P, xgb.DMatrix(Xa[a], label=y[a]), num_boost_round=2000)
    oof[b] = bst.predict(xgb.DMatrix(Xa[b]))
    test += bst.predict(dte) / 5
    print(f"{arm} fold {k}: {roc_auc_score(y[b], oof[b]):.5f} | {time.time() - t0:.0f}s", flush=True)
print(f"{arm} OOF {roc_auc_score(y, oof):.5f}", flush=True)
out = Path(__file__).parent.parent / "ext" / f"own_{arm}"
out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{arm}_oof.npy", oof)
np.save(out / f"{arm}_test.npy", test)
