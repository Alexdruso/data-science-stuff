"""Nested zero-cell miner by size: 1-D / 2-D cells (16 quantile bins or exact values) with 0 training-fold
positives and >= nmin training-fold rows are floored on the val fold, on top of pool_v13b_nz (Z1/Z3 already floored)."""
import itertools, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from data_science_stuff.kaggle.stacking import floor_rows
from data_science_stuff.kaggle.cv import fold_assignment
nmin = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True); y = tr.is_fraud.values.astype(int)
p = pd.read_parquet("results/oof_pool_v13b_nz.parquet").set_index("id").loc[tr.id].pred.values
cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
C = {}
for c in cols:
    s = tr[c]
    if s.dtype == object or s.dtype == bool or s.nunique() <= 32:
        C[c] = pd.factorize(s, sort=True)[0].astype(np.int64)
    else:
        C[c] = np.searchsorted(np.unique(np.quantile(s, np.linspace(0, 1, 17)[1:-1])), s, side="right").astype(np.int64)
K = {c: int(C[c].max()) + 1 for c in cols}
sets = [(c,) for c in cols] + list(itertools.combinations(cols, 2))
base = roc_auc_score(y, p)
for seed in (42, 7):
    fold = fold_assignment(y, seed=seed); flag = np.zeros(len(y), bool); ups = 0; ncells = []
    for f in range(1, 6):
        t, va = fold != f, fold == f
        zv = np.zeros(len(y), bool); nc = 0
        for s in sets:
            key = C[s[0]] if len(s) == 1 else C[s[0]] * K[s[1]] + C[s[1]]
            mm = int(key.max()) + 1
            n = np.bincount(key[t], minlength=mm); k = np.bincount(key[t], weights=y[t], minlength=mm)
            zc = (k == 0) & (n >= nmin)
            if zc.any():
                nc += zc.sum(); zv |= zc[key] & va
        flag |= zv; ncells.append(nc)
        ups += roc_auc_score(y[va], floor_rows(p[va], zv[va])) > roc_auc_score(y[va], p[va])
    print(f"nmin {nmin} seed {seed}: cells/fold {ncells}, flagged {flag.sum()} pos {y[flag].sum()}, "
          f"delta {roc_auc_score(y, floor_rows(p, flag)) - base:+.6f} ups {ups}/5", flush=True)
