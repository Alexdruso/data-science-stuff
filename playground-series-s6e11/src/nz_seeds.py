import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
from data_science_stuff.kaggle.stacking import floor_rows, nested_lr_stack
z = np.load("results/pool_lab_v13b.npz"); Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
for seeds in [(1, 2, 3), (4, 5, 6), (21, 22, 23)]:
    full = roc_auc_score(y, floor_rows(nested_lr_stack(Xo, y, seeds=seeds).oof, zone))
    nz = roc_auc_score(y, floor_rows(nested_lr_stack(Xo, y, seeds=seeds, fit_mask=~zone).oof, zone))
    print(seeds, f"full+floor {full:.6f} nz+floor {nz:.6f} diff {nz - full:+.6f}", flush=True)
