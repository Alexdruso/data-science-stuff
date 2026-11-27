"""S17-6: monotone-constrained XGBoost member. Per fold, every numeric/bool column whose training-fold Spearman with the
label exceeds |0.01| gets a monotone constraint of that sign; categoricals unconstrained. Raw columns, fixed rounds,
5-fold community split, test = fold mean.   python src/mono_trees.py ARM"""
import os, sys, time
from pathlib import Path
import numpy as np, polars as pl, xgboost as xgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
from features import BOOL_COLS, CAT_COLS, NUM_COLS, RAW_COLS, TARGET, build_features
from data_science_stuff.kaggle.cv import fold_assignment
ARMS = {"mono_d4": dict(max_depth=4, learning_rate=0.05, n=1500), "mono_d2": dict(max_depth=2, learning_rate=0.1, n=2000)}
arm = sys.argv[1]; A = ARMS[arm]
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None))
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None))
y = tr[TARGET].to_numpy().astype(int); folds = fold_assignment(y)
X, Xt = tr.select(RAW_COLS).to_pandas(), te.select(RAW_COLS).to_pandas()
for c in BOOL_COLS:
    X[c] = X[c].astype(int); Xt[c] = Xt[c].astype(int)
for c in CAT_COLS:
    X[c] = X[c].astype("category"); Xt[c] = Xt[c].astype(X[c].dtype)
dte = xgb.DMatrix(Xt, enable_categorical=True)
oof, test = np.zeros(len(y)), np.zeros(len(Xt))
for k in range(1, 6):
    t0 = time.time(); a, b = folds != k, folds == k
    mono = []
    for c in X.columns:
        if c in CAT_COLS:
            mono.append(0); continue
        r = spearmanr(X.loc[a, c].values, y[a]).statistic
        mono.append(int(np.sign(r)) if abs(r) > 0.01 else 0)
    p = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": A["max_depth"], "learning_rate": A["learning_rate"],
         "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 512, "seed": 0, "nthread": int(os.environ.get("NTHREAD", 4)),
         "monotone_constraints": "(" + ",".join(map(str, mono)) + ")"}
    bst = xgb.train(p, xgb.DMatrix(X[a], y[a], enable_categorical=True), A["n"])
    oof[b] = bst.predict(xgb.DMatrix(X[b], enable_categorical=True)); test += bst.predict(dte) / 5
    print(f"{arm} fold {k}: {roc_auc_score(y[b], oof[b]):.5f} | {sum(m != 0 for m in mono)} constrained | {time.time() - t0:.0f}s", flush=True)
print(f"{arm} OOF {roc_auc_score(y, oof):.5f}", flush=True)
out = Path(__file__).parent.parent / "ext" / "own_mono"; out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{arm}_oof.npy", oof); np.save(out / f"{arm}_test.npy", test)
