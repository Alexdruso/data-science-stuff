"""S17-4: LightGBM linear_tree (piecewise-linear leaves) member, raw columns, 5-fold community split, fixed rounds
(no early stopping on the scored fold), test = fold mean.   python src/linear_trees.py ARM"""
import os, sys, time
from pathlib import Path
import numpy as np, polars as pl, lightgbm as lgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_COLS, RAW_COLS, TARGET, build_features
from data_science_stuff.kaggle.cv import fold_assignment
ARMS = {"lt_l8": dict(num_leaves=8, learning_rate=0.03, n=1200, linear_lambda=1.0),
        "lt_l4": dict(num_leaves=4, learning_rate=0.05, n=1500, linear_lambda=1.0)}
arm = sys.argv[1]; A = dict(ARMS[arm]); n = A.pop("n")
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None))
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None))
y = tr[TARGET].to_numpy().astype(int); folds = fold_assignment(y)
X, Xt = tr.select(RAW_COLS).to_pandas(), te.select(RAW_COLS).to_pandas()
for c in CAT_COLS:
    X[c] = X[c].astype("category"); Xt[c] = Xt[c].astype(X[c].dtype)
p = dict(objective="binary", linear_tree=True, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8,
         bagging_freq=1, max_bin=255, seed=0, verbose=-1, num_threads=int(os.environ.get("NTHREAD", 4)), **A)
oof, test = np.zeros(len(y)), np.zeros(len(Xt))
for k in range(1, 6):
    t0 = time.time(); a, b = folds != k, folds == k
    bst = lgb.train(p, lgb.Dataset(X[a], y[a]), n)
    oof[b] = bst.predict(X[b]); test += bst.predict(Xt) / 5
    print(f"{arm} fold {k}: {roc_auc_score(y[b], oof[b]):.5f} | {time.time() - t0:.0f}s", flush=True)
print(f"{arm} OOF {roc_auc_score(y, oof):.5f}", flush=True)
out = Path(__file__).parent.parent / "ext" / "own_lintree"; out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{arm}_oof.npy", oof); np.save(out / f"{arm}_test.npy", test)
