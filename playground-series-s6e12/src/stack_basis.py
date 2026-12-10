"""S-3: extra per-member basis terms in the stacker (extends --rank_raw, which was +0.000064).

For the raw (standardized log-odds) columns of the members selected by --pat, add
  sq : r*|r|                (signed curvature: lets the LR over/under-trust a member's extremes)
  hi : max(0, r - q95), lo : min(0, r - q05)   (tail hinges, quantiles on the OOF column)
to the cached pool matrix and compare nested-LR AUC with the cached base.

    python src/stack_basis.py --pool pool_v6 --C 0.002 --arms sq hinge
"""
import argparse
import re
from pathlib import Path

import numpy as np

from data_science_stuff.kaggle.stacking import nested_lr_stack

R = Path(__file__).parent.parent / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="pool_v6")
ap.add_argument("--C", type=float, default=0.002)
ap.add_argument("--pat", default=r"gen|gtf|causal|gpt|nll|_ar|lm_|ex_|clm|token_first|wllr|perm|order|rev")
ap.add_argument("--arms", nargs="+", default=["sq", "hinge"])
ap.add_argument("--seeds", type=int, nargs="+", default=[7, 13, 99])
a = ap.parse_args()
z = np.load(R / f"{a.pool}.npz")
names, y = z["names"], z["y"]
X = z["Xo"].astype(np.float64)
sel = [j for j, n in enumerate(names) if n.startswith("raw:") and re.search(a.pat, n.lower())]
print(f"{len(sel)} generative raw columns of {X.shape[1]}", flush=True)
base = nested_lr_stack(X, y, c=a.C, seeds=a.seeds)
print(f"base {base.auc:.6f}", flush=True)
R_ = X[:, sel]
extra = {"sq": [R_ * np.abs(R_) / 3.0]}
q05, q95 = np.quantile(R_, 0.05, 0), np.quantile(R_, 0.95, 0)
extra["hinge"] = [np.maximum(0, R_ - q95), np.minimum(0, R_ - q05)]
for arm in a.arms:
    E = np.column_stack(extra[arm])
    E = (E - E.mean(0)) / (E.std(0) + 1e-12)
    s = nested_lr_stack(np.column_stack([X, E]), y, c=a.C, seeds=a.seeds)
    d = s.auc - base.auc
    # paired bootstrap of the delta on the nested OOF logits
    rng = np.random.default_rng(0)
    from sklearn.metrics import roc_auc_score
    ds = []
    for _ in range(50):
        i = rng.integers(0, len(y), len(y))
        ds.append(roc_auc_score(y[i], s.oof[i]) - roc_auc_score(y[i], base.oof[i]))
    print(f"  + {arm} ({E.shape[1]} cols): {s.auc:.6f} delta {d:+.6f} boot sd {np.std(ds):.6f}", flush=True)
