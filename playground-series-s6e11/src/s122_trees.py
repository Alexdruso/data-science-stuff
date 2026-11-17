"""S12-2b: XGB d2 raw (max_bin 2048), fold k, with/without the S12-2 pseudo-labelled test rows (teacher = fold-k LM).
Writes results/_s122x_{base,pseudo}/f<k>_val.npy."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_COLS, RAW_COLS, TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment

D = Path(__file__).parent.parent / "data"
RES = Path(__file__).parent.parent / "results"
k = 1
df = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None))
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None))
y = df[TARGET].to_numpy().astype(int)
f = fold_assignment(y)
X = pd.concat([df.select(RAW_COLS).to_pandas(), te.select(RAW_COLS).to_pandas()], ignore_index=True)
for c in CAT_COLS:
    X[c] = X[c].astype("category")
ntr = len(df)
lo = np.load(RES / "_lmord_f1_test.npy")
# test order: lm_orders scored test rows in id order; build_features sorts by id -> same order
sh = brentq(lambda c: expit(lo + c).mean() - y.mean(), -20, 20)
yt = (np.random.default_rng(3000 + k).random(len(lo)) < expit(lo + sh)).astype(int)
tr, va = np.flatnonzero(f != k), np.flatnonzero(f == k)
p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "max_depth": 2, "learning_rate": 0.05,
     "max_bin": 2048, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "nthread": 4, "seed": 0}
dva = xgb.DMatrix(X.iloc[va], y[va], enable_categorical=True)
for arm in ("base", "pseudo"):
    idx = tr if arm == "base" else np.concatenate([tr, ntr + np.arange(len(lo))])
    yy = y[tr] if arm == "base" else np.concatenate([y[tr], yt])
    b = xgb.train(p, xgb.DMatrix(X.iloc[idx], yy, enable_categorical=True), 6000, evals=[(dva, "va")],
                  early_stopping_rounds=300, verbose_eval=False)
    pr = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
    (RES / f"_s122x_{arm}").mkdir(exist_ok=True)
    np.save(RES / f"_s122x_{arm}" / f"f{k}_val.npy", pr)
    print(arm, f"auc {roc_auc_score(y[va], pr):.5f} iters {b.best_iteration}", flush=True)
