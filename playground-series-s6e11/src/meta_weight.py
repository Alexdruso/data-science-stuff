"""S16-1: nz meta fit with sample weights up-weighting the low label-free-consensus region (v15 cache, zones floored)."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, str(Path(__file__).parent))
from zone_floor import FL
from data_science_stuff.kaggle.stacking import floor_rows

R = Path(__file__).parent.parent / "results"
z = np.load(R / "pool_lab_v15.npz"); X, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv(R.parent / "data" / "train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
cons = X.mean(axis=1); low = cons < np.quantile(cons, 0.85)
for lam in [float(a) for a in sys.argv[1:]]:
    w = 1 + lam * low
    oof = np.zeros(len(y))
    for s in (7, 13, 99):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            a = a[~zone[a]]
            lr = LogisticRegression(C=0.01, max_iter=5000).fit(X[a], y[a], sample_weight=w[a])
            oof[b] += lr.decision_function(X[b]) / 3
    print(f"lam {lam}: {roc_auc_score(y, floor_rows(oof, zone)):.6f}", flush=True)
