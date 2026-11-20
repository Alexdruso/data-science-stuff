"""Members' rank-logits recomputed within non-zone rows (zone rows set to the minimum), nz fit + floor."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
from data_science_stuff.kaggle.stacking import floor_rows, nested_lr_stack, rank_logit
z = np.load("results/pool_lab_v13b.npz"); Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
X2 = np.empty_like(Xo)
for j in range(Xo.shape[1]):
    r = rank_logit(Xo[~zone, j]); X2[~zone, j] = r; X2[zone, j] = r.min()
X2 = (X2 - X2[~zone].mean(0)) / X2[~zone].std(0)
res = nested_lr_stack(X2, y, fit_mask=~zone)
print(f"rerank nz fit floored {roc_auc_score(y, floor_rows(res.oof, zone)):.6f} (v13b_nz .952783)", flush=True)
