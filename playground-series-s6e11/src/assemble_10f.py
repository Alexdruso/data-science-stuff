"""Assemble a 10-fold Kaggle LM leg: f{k}_val.npy (rows np.flatnonzero(folds10 == k)) + f{k}_test.npy, k = 1..10,
found anywhere under the given dirs -> <out>/oof.npy, <out>/test.npy (id-sorted order)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
out = Path(sys.argv[1]); dirs = [Path(d) for d in sys.argv[2:]]
y = pd.read_csv("data/train.csv").sort_values("id").is_fraud.values.astype(int)
folds = np.zeros(len(y), np.int64)
for f, (_, va) in enumerate(StratifiedKFold(10, shuffle=True, random_state=42).split(np.zeros(len(y)), y), 1):
    folds[va] = f
oof = np.full(len(y), np.nan); tests = []
for k in range(1, 11):
    v = [p for d in dirs for p in d.rglob(f"f{k}_val.npy") if "_first" in str(p)]
    t = [p for d in dirs for p in d.rglob(f"f{k}_test.npy") if "_first" in str(p)]
    if not v:
        print(f"fold {k}: missing"); continue
    idx = np.flatnonzero(folds == k); a = np.load(v[0]); assert len(a) == len(idx)
    oof[idx] = a; print(f"fold {k}: val auc {roc_auc_score(y[idx], a):.5f}", "test" if t else "NO TEST")
    if t: tests.append(np.load(t[0]))
ok = ~np.isnan(oof)
print(f"OOF rows {ok.sum()} auc {roc_auc_score(y[ok], oof[ok]):.5f}; test folds {len(tests)}")
if ok.all() and len(tests) == 10:
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof); np.save(out / "test.npy", np.mean(tests, 0)); print("saved", out)
