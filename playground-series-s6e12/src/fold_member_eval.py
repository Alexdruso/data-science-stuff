"""Fold-level read of new members inside a cached pool member matrix.

    python src/fold_member_eval.py _clm_first_ep8_first [_other ...] [--pool pool_v1] [--fold 1] [--joint]

Uses only the rows of one member-CV fold (the rows a fold pilot has scores for). Base = the cached
pool matrix (`results/<pool>.npz`, written by `pool_stack.py --cache`); nested LR (C scaled up for
the 5x fewer rows), 3 nest seeds, with and without each new column. Reads directories
`results/<dir>/f{fold}_val.npy` (clm_leg / Kaggle outputs). Ported from s6e11, where a pass needed
>= +0.0001 and the order-redraw noise of an LM column was ~3e-5.
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from data_science_stuff.kaggle.cv import fold_assignment
from data_science_stuff.kaggle.stacking import nested_lr_stack, rank_logit

R = Path(__file__).parent.parent / "results"
ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="*")
ap.add_argument("--pool", default="pool_v2")
ap.add_argument("--fold", type=int, default=1)
ap.add_argument("--joint", action="store_true", help="also add all dirs together")
ap.add_argument("--c", type=float, default=0.005)
a = ap.parse_args()
z = np.load(R / f"{a.pool}.npz")
y = z["y"]
m = fold_assignment(y) == a.fold
ys = y[m]
B = np.column_stack([rank_logit(c) for c in z["Xo"][m].T])
best = max(range(B.shape[1]), key=lambda j: roc_auc_score(ys, B[:, j]))
b = nested_lr_stack(B, ys, c=a.c).auc
print(f"fold {a.fold}: {B.shape[1]} members, base {b:.6f}", flush=True)
cols = []
for d in a.dirs:
    v = rank_logit(np.load(R / d / f"f{a.fold}_val.npy"))
    cols.append(v)
    delta = nested_lr_stack(np.column_stack([B, v]), ys, c=a.c).auc - b
    print(f"  {d:40s} solo {roc_auc_score(ys, v):.5f}  delta {delta:+.6f}"
          f"  maxcorr {max(np.corrcoef(v, B[:, j])[0, 1] for j in range(B.shape[1])):.4f}", flush=True)
if a.joint and len(cols) > 1:
    delta = nested_lr_stack(np.column_stack([B, *cols]), ys, c=a.c).auc - b
    print(f"  joint ({len(cols)}) delta {delta:+.6f}", flush=True)
