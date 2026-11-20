"""Nested pure-negative leaf mining with a decision tree (generalised zero zones)."""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
sys.path.insert(0, "src")
from zone_floor import FL
from data_science_stuff.kaggle.cv import fold_assignment
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True); y = tr.is_fraud.values.astype(int)
p = pd.read_parquet("results/oof_pool_v13b.parquet").set_index("id").loc[tr.id].pred.to_numpy()
X = tr.drop(columns=["id", "is_fraud"]).copy()
for c in X.columns:
    if X[c].dtype == object: X[c] = pd.factorize(X[c], sort=True)[0]
X["n_flags"] = (tr[FL].astype(int).sum(1) + (tr.cvv_retry_count > 0) + (tr.prior_disputes > 0)).values
X = X.astype(float).values
U = lambda v: (rankdata(v) - .5) / len(v)
fold = fold_assignment(y)
for msl in [500, 1000, 2000, 4000]:
    for depth in [6, 10, 16]:
        flag = np.zeros(len(y), bool); ups = 0
        for f in range(1, 6):
            t, va = fold != f, fold == f
            dt = DecisionTreeClassifier(min_samples_leaf=msl, max_depth=depth, class_weight={0: 1, 1: 20}, random_state=0).fit(X[t], y[t])
            lt = dt.apply(X[t]); k = np.bincount(lt, weights=y[t], minlength=dt.tree_.node_count)
            zero = k == 0
            zv = zero[dt.apply(X[va])]
            flag[va] = zv
            ups += roc_auc_score(y[va], U(p[va]) - 3 * zv) > roc_auc_score(y[va], p[va])
        d = roc_auc_score(y, U(p) - 3 * flag) - roc_auc_score(y, p)
        print(f"msl {msl} depth {depth}: flagged {flag.sum()} pos {y[flag].sum()} delta {d:+.6f} ups {ups}/5", flush=True)
