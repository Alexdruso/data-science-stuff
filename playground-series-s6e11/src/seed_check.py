"""Robustness of adding member(s) to the v13b_nz framework across nested-split seed triples."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
from data_science_stuff.kaggle.stacking import floor_rows, nested_lr_stack, rank_logit
import os; z = np.load(os.environ.get("POOL_CACHE", "results/pool_lab_v13b.npz")); Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
new = np.column_stack([rank_logit(np.load(f)) for f in sys.argv[1:]])
sc = lambda X, s: roc_auc_score(y, floor_rows(nested_lr_stack(X, y, seeds=s, fit_mask=~zone).oof, zone))
for s in [tuple(int(a) for a in t.split(",")) for t in os.environ.get("SEEDS", "1,2,3;4,5,6;21,22,23").split(";")]:
    b = sc(Xo, s); a = sc(np.column_stack([Xo, new]), s)
    print(s, f"base {b:.6f} +new {a:.6f} delta {a - b:+.6f}", flush=True)
