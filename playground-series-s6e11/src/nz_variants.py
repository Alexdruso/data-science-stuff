"""Variants of the non-zone meta fit on the v13b cache."""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
z = np.load("results/pool_lab_v13b.npz"); Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
z13 = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
z1234 = z13 | ((v <= 4.1) & (m <= 20)) | (cl & (v <= 6) & (m <= 25))
U = lambda a: (rankdata(a) - .5) / len(a)
def run(excl, C):
    o = np.zeros(len(y))
    for s in (7, 13, 99):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(Xo, y):
            a = a[~excl[a]]
            o[b] += LogisticRegression(C=C, max_iter=5000).fit(Xo[a], y[a]).decision_function(Xo[b]) / 3
    return roc_auc_score(y, U(o) - 3 * z13)
for name, excl, C in [("excl z1234 C.01", z1234, .01), ("excl z13 C.005", z13, .005), ("excl z13 C.02", z13, .02)]:
    print(name, f"{run(excl, C):.6f}", flush=True)
