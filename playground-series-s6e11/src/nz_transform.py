import sys
import numpy as np, pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
from data_science_stuff.kaggle.stacking import floor_rows, nested_lr_stack
z = np.load("results/pool_lab_v13b.npz"); Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
u = expit(Xo)
for name, X in [("probit", norm.ppf(u)), ("probit*1.6", 1.6 * norm.ppf(u)), ("logit+cubic-tail", Xo + 0.01 * Xo**3)]:
    print(name, f"{roc_auc_score(y, floor_rows(nested_lr_stack(X, y, fit_mask=~zone).oof, zone)):.6f} (v13b_nz .952783)", flush=True)
