"""SIM-2 CPU students on data/<S6E11_DATA>: XGB d2 raw (max_bin 2048), fold k. Saves results/_simxgb_d2/f<k>_val.npy."""
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_COLS, RAW_COLS, TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment

DATA = Path(__file__).parent.parent / "data" / os.environ.get("S6E11_DATA", "")
RES = Path(__file__).parent.parent / "results"
k = int(sys.argv[1]) if len(sys.argv) > 1 else 1
df = build_features(pl.read_csv(DATA / "train.csv", infer_schema_length=None))
y = df[TARGET].to_numpy().astype(int)
f = fold_assignment(y)
X = df.select(RAW_COLS).to_pandas()
for c in CAT_COLS:
    X[c] = X[c].astype("category")
tr, va = f != k, f == k
p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "max_depth": 2, "learning_rate": 0.05,
     "max_bin": 2048, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "nthread": 4, "seed": 0}
dtr = xgb.DMatrix(X[tr], y[tr], enable_categorical=True)
dva = xgb.DMatrix(X[va], y[va], enable_categorical=True)
b = xgb.train(p, dtr, 6000, evals=[(dva, "va")], early_stopping_rounds=300, verbose_eval=False)
pr = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
out = RES / f"_sim{os.environ.get('S6E11_DATA', '')}xgb_d2"
out.mkdir(exist_ok=True)
np.save(out / f"f{k}_val.npy", pr)
print(f"fold {k} xgb d2 raw auc {roc_auc_score(y[va], pr):.5f} iters {b.best_iteration}", flush=True)
