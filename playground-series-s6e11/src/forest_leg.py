"""S18-1: bagged deep-tree member (RandomForest / ExtraTrees). Every pool tree is boosted (additive, shallow);
a forest averages deep, independently grown trees — a different estimator of P(y|x) (local frequency in
large leaves). Raw columns (categoricals one-hot), fixed size, 5-fold community split, test = fold mean.
    python src/forest_leg.py ARM"""
import os, sys, time
from pathlib import Path
import numpy as np, polars as pl, pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
from features import BOOL_COLS, CAT_COLS, RAW_COLS, TARGET, build_features
from data_science_stuff.kaggle.cv import fold_assignment
NJ = int(os.environ.get("NTHREAD", 4))
ARMS = {"rf_l50": lambda: RandomForestClassifier(300, min_samples_leaf=50, max_features=0.33, n_jobs=NJ, random_state=0),
        "et_l50": lambda: ExtraTreesClassifier(300, min_samples_leaf=50, max_features=0.5, n_jobs=NJ, random_state=0),
        "rf_l200": lambda: RandomForestClassifier(300, min_samples_leaf=200, max_features=0.33, n_jobs=NJ, random_state=0)}
arm = sys.argv[1]
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None))
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None))
y = tr[TARGET].to_numpy().astype(int); folds = fold_assignment(y)
both = pd.concat([tr.select(RAW_COLS).to_pandas(), te.select(RAW_COLS).to_pandas()], ignore_index=True)
for c in BOOL_COLS:
    both[c] = both[c].astype(int)
both = pd.get_dummies(both, columns=list(CAT_COLS), dtype=np.float32).astype(np.float32)
X, Xt = both.iloc[: len(y)].values, both.iloc[len(y):].values
oof, test = np.zeros(len(y)), np.zeros(len(Xt))
for k in range(1, 6):
    t0 = time.time(); a, b = folds != k, folds == k
    m = ARMS[arm]().fit(X[a], y[a])
    oof[b] = m.predict_proba(X[b])[:, 1]; test += m.predict_proba(Xt)[:, 1] / 5
    print(f"{arm} fold {k}: {roc_auc_score(y[b], oof[b]):.5f} | {time.time() - t0:.0f}s", flush=True)
    del m
print(f"{arm} OOF {roc_auc_score(y, oof):.5f}", flush=True)
out = Path(__file__).parent.parent / "ext" / "own_forest"; out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{arm}_oof.npy", oof); np.save(out / f"{arm}_test.npy", test)
