"""PR-48: deliberately overfit tree members (no early stopping), 5-fold community split, test = fold mean.
    python src/overfit_trees.py ARM      (arms below)"""
import os, sys
from pathlib import Path
import numpy as np, polars as pl, xgboost as xgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_COLS, RAW_COLS, TARGET, build_features
from data_science_stuff.kaggle.cv import fold_assignment
ARMS = {"xgb_d10": dict(max_depth=10, learning_rate=0.05, n=1500, mcw=1),
        "xgb_d14": dict(max_depth=14, learning_rate=0.05, n=1000, mcw=1)}
arm = sys.argv[1]; A = ARMS[arm]
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None))
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None))
y = tr[TARGET].to_numpy().astype(int); folds = fold_assignment(y)
X, Xt = tr.select(RAW_COLS).to_pandas(), te.select(RAW_COLS).to_pandas()
for c in CAT_COLS:
    X[c] = X[c].astype("category"); Xt[c] = Xt[c].astype(X[c].dtype)
dte = xgb.DMatrix(Xt, enable_categorical=True)
p = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": A["max_depth"], "learning_rate": A["learning_rate"],
     "min_child_weight": A["mcw"], "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 256, "seed": 0,
     "nthread": int(os.environ.get("NTHREAD", 6))}
oof, test = np.zeros(len(y)), np.zeros(len(Xt))
for k in range(1, 6):
    a, b = folds != k, folds == k
    bst = xgb.train(p, xgb.DMatrix(X[a], y[a], enable_categorical=True), A["n"])
    oof[b] = bst.predict(xgb.DMatrix(X[b], enable_categorical=True)); test += bst.predict(dte) / 5
    print(f"{arm} fold {k}: {roc_auc_score(y[b], oof[b]):.5f}", flush=True)
print(f"{arm} OOF {roc_auc_score(y, oof):.5f}", flush=True)
out = Path(__file__).parent.parent / "ext" / "own_trees"; out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{arm}_oof.npy", oof); np.save(out / f"{arm}_test.npy", test)
