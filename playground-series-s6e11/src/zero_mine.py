"""Nested mining of structural zero-fraud cells (generator top-k artefact).

Per outer fold: on the 4 training folds, discretise every column (exact value when
<=64 distinct, else `nb` quantile bins), count rows n / positives k / pool-expected
positives E (sum of calibrated pool OOF probs) per 1-D and 2-D cell. A cell is a
"zero cell" if k == 0 and E >= emin. Val rows in any zero cell are floored below all
others (rank - 3). Reports per-fold and overall AUC delta on the pool OOF.
"""
import argparse, itertools
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import sys; sys.path.insert(0, "src")
from zone_floor import zones

ap = argparse.ArgumentParser()
ap.add_argument("--oof", default="results/oof_pool_v13b.parquet")
ap.add_argument("--nb", type=int, default=32)
ap.add_argument("--emin", type=float, default=8.0)
ap.add_argument("--order", type=int, default=2)
ap.add_argument("--with_public", action="store_true")
a = ap.parse_args()

tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
y = tr.is_fraud.values.astype(int)
from data_science_stuff.kaggle.cv import fold_assignment
fold = fold_assignment(y)
p = pd.read_parquet(a.oof).set_index("id").loc[tr.id].pred.to_numpy()
cols = [c for c in tr.columns if c not in ("id", "is_fraud")]
codes = {}
for c in cols:
    v = tr[c]
    if v.dtype == object or v.dtype == bool or v.nunique() <= 64:
        codes[c] = pd.factorize(v, sort=True)[0]
    else:
        codes[c] = np.searchsorted(np.unique(np.quantile(v, np.linspace(0, 1, a.nb + 1)[1:-1])), v, side="right")
C = {c: codes[c].astype(np.int64) for c in cols}
K = {c: C[c].max() + 1 for c in cols}

def U(v): return (rankdata(v) - .5) / len(v)
z12, z34 = zones(tr)
pub = z12 | z34
deltas = []; flagged = np.zeros(len(y), bool)
for f in range(1, 6):
    tri, vai = fold != f, fold == f
    zero_val = np.zeros(vai.sum(), bool)
    ncell = 0
    sets = [(c,) for c in cols]
    if a.order >= 2: sets += list(itertools.combinations(cols, 2))
    for s in sets:
        key = C[s[0]] if len(s) == 1 else C[s[0]] * K[s[1]] + C[s[1]]
        m = int(key.max()) + 1
        k = np.bincount(key[tri], weights=y[tri], minlength=m)
        E = np.bincount(key[tri], weights=p[tri], minlength=m)
        z = (k == 0) & (E >= a.emin)
        if z.any():
            ncell += z.sum(); zero_val |= z[key[vai]]
    pv, yv = p[vai], y[vai]
    if a.with_public: zero_val |= pub[vai]
    post = U(pv) - 3 * zero_val
    d = roc_auc_score(yv, post) - roc_auc_score(yv, pv)
    deltas.append(d); flagged[np.where(vai)[0][zero_val]] = True
    print(f"fold {f}: cells {ncell}, val flagged {zero_val.sum()} (pos {yv[zero_val].sum()}, pool E {pv[zero_val].sum():.1f}), "
          f"overlap public {np.mean(pub[vai][zero_val]) if zero_val.any() else 0:.2f}, delta {d:+.6f}")
post = U(p) - 3 * flagged
print(f"overall: flagged {flagged.sum()} pos {y[flagged].sum()}, delta {roc_auc_score(y, post) - roc_auc_score(y, p):+.6f}; "
      f"mean fold delta {np.mean(deltas):+.6f}; public-only {roc_auc_score(y, U(p) - 3*pub) - roc_auc_score(y, p):+.6f}")
