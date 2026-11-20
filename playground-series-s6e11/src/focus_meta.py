"""Stacker fitted only on rows whose label-free consensus score (mean member rank-logit) is above
quantile q (+ zone rows excluded); the fitted LR is applied to all rows; zone rows floored."""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
z = np.load("results/pool_lab_v7.npz"); Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
U = lambda a: (rankdata(a) - .5) / len(a)
cons = Xo.mean(1)
qs = [float(a) for a in sys.argv[1:]] or [0.1, 0.3, 0.5]
for q in qs:
    keep = (cons > np.quantile(cons, q)) & ~zone
    o = np.zeros(len(y))
    for s in (7, 13, 99):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(Xo, y):
            ai = a[keep[a]]
            o[b] += LogisticRegression(C=0.01, max_iter=5000).fit(Xo[ai], y[ai]).decision_function(Xo[b]) / 3
    print(f"q {q}: fit rows {keep.sum()} pos {y[keep].sum()} | raw {roc_auc_score(y, o):.6f} floored {roc_auc_score(y, U(o) - 3 * zone):.6f}", flush=True)
