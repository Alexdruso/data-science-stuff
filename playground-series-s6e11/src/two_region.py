import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
from data_science_stuff.kaggle.stacking import floor_rows
z = np.load("results/pool_lab_v13b.npz"); Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
cons = Xo.mean(1)
for q in (0.5, 0.8):
    hi = cons > np.quantile(cons[~zone], q)
    o = np.zeros(len(y))
    for s in (7, 13, 99):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(Xo, y):
            a = a[~zone[a]]
            for reg in (hi, ~hi):
                ai, bi = a[reg[a]], b[reg[b]]
                o[bi] += LogisticRegression(C=0.01, max_iter=5000).fit(Xo[ai], y[ai]).decision_function(Xo[bi]) / 3
    print(f"split q {q}: pos in high {y[hi].sum()} / low {y[~hi & ~zone].sum()} | floored {roc_auc_score(y, floor_rows(o, zone)):.6f} (v13b_nz .952783)", flush=True)
