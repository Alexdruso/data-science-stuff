"""Price a set of new members JOINTLY inside a cached pool (rank-logit + standardized raw, like --rank_raw).

    python src/pool_add_joint.py --pool pool_v6 --C 0.002 --files a_oof.npy b_oof.npy ...
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from data_science_stuff.kaggle.stacking import logit, nested_lr_stack, rank_logit

R = Path(__file__).parent.parent / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="pool_v6")
ap.add_argument("--C", type=float, default=0.002)
ap.add_argument("--files", nargs="+")
ap.add_argument("--no_raw", action="store_true")
a = ap.parse_args()
z = np.load(R / f"{a.pool}.npz")
X, y = z["Xo"].astype(np.float64), z["y"]
cols = []
for f in a.files:
    v = np.load(f).astype(np.float64).ravel()
    cols.append(rank_logit(v))
    if not a.no_raw:
        r = logit(v, eps=1e-7) if v.min() >= 0 and v.max() <= 1 else v
        cols.append((r - r.mean()) / r.std())
base = nested_lr_stack(X, y, c=a.C)
s = nested_lr_stack(np.column_stack([X, *cols]), y, c=a.C)
rng = np.random.default_rng(0)
ds = []
for _ in range(50):
    i = rng.integers(0, len(y), len(y))
    ds.append(roc_auc_score(y[i], s.oof[i]) - roc_auc_score(y[i], base.oof[i]))
print(f"base {base.auc:.6f}  + {len(a.files)} members ({len(cols)} cols): {s.auc:.6f}  delta {s.auc - base.auc:+.6f}"
      f"  boot sd {np.std(ds):.6f}", flush=True)
