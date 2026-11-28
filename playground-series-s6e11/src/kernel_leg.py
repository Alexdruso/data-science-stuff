"""S18-4: RBF kernel machine member — Nystroem features (n_components 2000, gamma by median heuristic) of rank-gauss numerics
+ one-hot categoricals, then L2 logistic regression. A kernel smoother is neither additive (GLM/EBM/trees) nor learned
(MLP/LM). 5-fold community split, test = fold mean.   python src/kernel_leg.py ARM"""
import os, sys, time
from pathlib import Path
import numpy as np, polars as pl, pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import QuantileTransformer
sys.path.insert(0, str(Path(__file__).parent))
from features import BOOL_COLS, CAT_COLS, NUM_COLS, RAW_COLS, TARGET, build_features
from data_science_stuff.kaggle.cv import fold_assignment
ARMS = {"rbf_g1": 1.0, "rbf_g3": 3.0}  # gamma multiplier on 1 / (2 * median sq distance)
arm = sys.argv[1]
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None))
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None))
y = tr[TARGET].to_numpy().astype(int); folds = fold_assignment(y)
both = pd.concat([tr.select(RAW_COLS).to_pandas(), te.select(RAW_COLS).to_pandas()], ignore_index=True)
num = [c for c in RAW_COLS if c not in CAT_COLS and c not in BOOL_COLS]
xn = QuantileTransformer(n_quantiles=2000, output_distribution="normal", subsample=None).fit_transform(both[num].values)
xc = pd.get_dummies(both[list(CAT_COLS)].astype(str), dtype=np.float32).values * 0.7
xb = both[list(BOOL_COLS)].astype(np.float32).values
x = np.hstack([xn, xc, xb]).astype(np.float32); X, Xt = x[: len(y)], x[len(y):]
rng = np.random.default_rng(0); s = X[rng.choice(len(X), 4000, replace=False)]
d2 = ((s[:2000, None, :] - s[None, 2000:, :]) ** 2).sum(-1); g = ARMS[arm] / (2 * np.median(d2))
print(arm, "gamma", g, flush=True)
oof, test = np.zeros(len(y)), np.zeros(len(Xt))
for k in range(1, 6):
    t0 = time.time(); a, b = folds != k, folds == k
    ny = Nystroem(gamma=g, n_components=2000, random_state=k).fit(X[a][rng.choice(a.sum(), 20000, replace=False)])
    Fa = ny.transform(X[a]).astype(np.float32)
    lr = LogisticRegression(C=0.1, max_iter=300).fit(Fa, y[a]); del Fa
    oof[b] = lr.decision_function(ny.transform(X[b])); test += lr.decision_function(ny.transform(Xt)) / 5
    print(f"{arm} fold {k}: {roc_auc_score(y[b], oof[b]):.5f} | {time.time() - t0:.0f}s", flush=True)
print(f"{arm} OOF {roc_auc_score(y, oof):.5f}", flush=True)
out = Path(__file__).parent.parent / "ext" / "own_kernel"; out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{arm}_oof.npy", oof); np.save(out / f"{arm}_test.npy", test)
