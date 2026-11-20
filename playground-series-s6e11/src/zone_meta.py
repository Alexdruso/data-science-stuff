"""Stacker fitted on non-zone rows only (zone rows floored) vs full-fit + floor, on cached v7 matrix."""
import sys
import numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
z = np.load(sys.argv[1] if len(sys.argv) > 1 else "results/pool_lab_v7.npz"); Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
assert (tr.is_fraud.values == y).all()
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
U = lambda a: (rankdata(a) - .5) / len(a)
res = {"full": np.zeros(len(y)), "nonzone": np.zeros(len(y))}
for s in (7, 13, 99):
    for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(Xo, y):
        for k, mask in (("full", np.ones(len(y), bool)), ("nonzone", ~zone)):
            tr_i = a[mask[a]]
            lr = LogisticRegression(C=0.01, max_iter=5000).fit(Xo[tr_i], y[tr_i])
            res[k][b] += lr.decision_function(Xo[b]) / 3
    print("seed", s, flush=True)
for k, o in res.items():
    print(k, f"raw {roc_auc_score(y, o):.6f} floored {roc_auc_score(y, U(o) - 3 * zone):.6f}", flush=True)
