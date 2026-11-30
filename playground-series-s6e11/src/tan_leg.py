"""S20-3: tree-augmented naive Bayes member (class-conditional Chow-Liu tree on binned columns).

    python src/tan_leg.py B   (B = numeric quantile bins, 16 or 32)
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from features import BOOL_COLS, CAT_COLS, NUM_COLS, TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment

B = int(sys.argv[1])
ALPHA = 10.0
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None)).to_pandas()
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None)).to_pandas()
y = tr[TARGET].values.astype(int)
folds = fold_assignment(y)
n = len(tr)
cols = list(NUM_COLS) + list(CAT_COLS) + list(BOOL_COLS)
X = []
for c in cols:
    allv = np.concatenate([tr[c].values, te[c].values])
    if c in NUM_COLS:
        edges = np.unique(np.quantile(allv, np.linspace(0, 1, B + 1)[1:-1]))
        X.append(np.searchsorted(edges, allv))
    else:
        X.append(np.unique(allv.astype(str), return_inverse=True)[1])
X = np.column_stack(X).astype(np.int64)
K = X.max(0) + 1
p = len(cols)


def cond_mi(a: np.ndarray) -> np.ndarray:
    M = np.zeros((p, p))
    for cls in (0, 1):
        r = a[y[a] == cls]
        w = len(r) / len(a)
        for i in range(p):
            for j in range(i + 1, p):
                J = np.bincount(X[r, i] * K[j] + X[r, j], minlength=K[i] * K[j]).reshape(K[i], K[j]) + 0.1
                J /= J.sum()
                pi, pj = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
                M[i, j] += w * float((J * np.log(J / (pi * pj))).sum())
    return M + M.T


oof, test = np.zeros(n), np.zeros(len(te))
for k in range(1, 6):
    t0 = time.time()
    a = np.where(folds != k)[0]
    b = np.where(folds == k)[0]
    ev = np.concatenate([b, n + np.arange(len(te))])
    M = cond_mi(a)
    T = minimum_spanning_tree(-M).toarray()
    adj = (T != 0) | (T.T != 0)
    parent = -np.ones(p, dtype=int)
    seen, stack = {0}, [0]
    while stack:
        u = stack.pop()
        for v_ in np.where(adj[u])[0]:
            if v_ not in seen:
                parent[v_] = u
                seen.add(v_)
                stack.append(v_)
    s = np.full(len(ev), np.log(y[a].mean() / (1 - y[a].mean())))
    for i in range(p):
        for cls, sign in ((1, 1.0), (0, -1.0)):
            r = a[y[a] == cls]
            mi = np.bincount(X[r, i], minlength=K[i]) + 0.5
            mi /= mi.sum()
            if parent[i] < 0:
                s += sign * np.log(mi[X[ev, i]])
                continue
            j = parent[i]
            J = np.bincount(X[r, j] * K[i] + X[r, i], minlength=K[i] * K[j]).reshape(K[j], K[i])
            P = (J + ALPHA * mi[None, :]) / (J.sum(1, keepdims=True) + ALPHA)
            s += sign * np.log(P[X[ev, j], X[ev, i]])
    oof[b] = s[: len(b)]
    test += s[len(b):] / 5
    edges = [(cols[i], cols[parent[i]]) for i in range(p) if parent[i] >= 0]
    print(f"B{B} fold {k}: {roc_auc_score(y[b], oof[b]):.5f} | {time.time() - t0:.0f}s", flush=True)
    if k == 1:
        print(edges, flush=True)
print(f"B{B} OOF {roc_auc_score(y, oof):.5f}", flush=True)
out = Path(__file__).parent.parent / "ext" / "own_tan"
out.mkdir(parents=True, exist_ok=True)
np.save(out / f"tan_b{B}_oof.npy", oof)
np.save(out / f"tan_b{B}_test.npy", test)
