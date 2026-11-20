"""Price new members on the pool_v13b_nz framework: v13b cache (or POOL_CACHE) + members under DIR(s),
nested LR C .01 fitted on non-zone rows, Z1∪Z3 floored. Base = same without new members (computed).

    python src/pool_add_nz.py ext/ds48/weni [--each]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from zone_floor import FL

from data_science_stuff.kaggle.stacking import floor_rows, load_oof_banks, nested_lr_stack, rank_logit

R = Path(__file__).parent.parent / "results"
z = np.load(os.environ.get("POOL_CACHE", R / "pool_lab_v13b.npz")); Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv(R.parent / "data" / "train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))


def score(X: np.ndarray) -> float:
    return float(roc_auc_score(y, floor_rows(nested_lr_stack(X, y, fit_mask=~zone).oof, zone)))


dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
mem = load_oof_banks(dirs, n_train=len(y), n_test=299984)
new = []
for k, (o, _) in sorted(mem.items()):
    if roc_auc_score(y, o) < 0.93:
        continue
    r = rank_logit(o)
    c = max(abs(np.corrcoef(r, Xo[:, j])[0, 1]) for j in range(Xo.shape[1]))
    if c < 0.9999 and all(abs(np.corrcoef(r, q)[0, 1]) < 0.9999 for _, q in new):
        new.append((k, r))
        print(f"new {k:60s} auc {roc_auc_score(y, o):.5f} maxcorr {c:.5f}", flush=True)
print(len(mem), "loaded,", len(new), "new", flush=True)
if new:
    base = float(os.environ.get("NZ_BASE", 0)) or score(Xo)
    print(f"base {base:.6f}", flush=True)
    if "--each" in sys.argv:
        for k, r in new:
            print(k, f"{score(np.column_stack([Xo, r])) - base:+.6f}", flush=True)
    print("together", f"{score(np.column_stack([Xo] + [r for _, r in new])) - base:+.6f}", flush=True)
