"""Stacker experiments on a cached pool matrix (`pool_stack.py --cache`).

    python src/pool_lab.py --pool pool_v1 --C 0.003 0.03
    python src/pool_lab.py --pool pool_v1 --add results_dir_or_npy ...   (member OOF arrays, n_train long)
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from data_science_stuff.kaggle.stacking import nested_lr_stack, rank_logit

R = Path(__file__).parent.parent / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="pool_v1")
ap.add_argument("--C", type=float, nargs="+", default=[0.01])
ap.add_argument("--add", nargs="*", default=[], help="npy files of extra OOF members")
ap.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 99])
a = ap.parse_args()
z = np.load(R / f"{a.pool}.npz")
X, y = z["Xo"].astype(np.float64), z["y"]
for C in a.C:
    base = nested_lr_stack(X, y, c=C, seeds=a.seeds).auc
    print(f"C {C}: base {base:.6f}", flush=True)
    for f in a.add:
        v = rank_logit(np.load(f).astype(np.float64).ravel())
        s = nested_lr_stack(np.column_stack([X, v]), y, c=C, seeds=a.seeds).auc
        print(f"  + {f}: solo {roc_auc_score(y, v):.5f} delta {s - base:+.6f}", flush=True)
