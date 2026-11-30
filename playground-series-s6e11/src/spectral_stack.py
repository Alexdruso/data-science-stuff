"""S20-2: spectral-truncation stacker (PCA top-k of the member matrix, then LR), v15 cache, non-zone fit + floor.

    POOL_CACHE=results/pool_lab_v15.npz python src/spectral_stack.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from zone_floor import FL

from data_science_stuff.kaggle.stacking import floor_rows

R = Path(__file__).parent.parent / "results"
z = np.load(os.environ.get("POOL_CACHE", R / "pool_lab_v15.npz"))
Xo, y = z["Xo"], z["y"].astype(int)
tr = pd.read_csv(R.parent / "data" / "train.csv").sort_values("id").reset_index(drop=True)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
base = float(os.environ.get("NZ_BASE", 0.952852))
KS = [10, 20, 40, 80, 187]
CS = [0.01, 1.0]
oof = {(k, c): np.zeros(len(y)) for k in KS for c in CS}
for sd in (7, 13, 99):
    for trn_all, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(Xo, y):
        trn = trn_all[~zone[trn_all]]
        mu, sg = Xo[trn].mean(0), Xo[trn].std(0) + 1e-9
        A = (Xo[trn] - mu) / sg
        _, s, vt = np.linalg.svd(A[::7], full_matrices=False)
        B = (Xo[va] - mu) / sg
        for k in KS:
            P = vt[:k].T
            Ztr, Zva = A @ P, B @ P
            for c in CS:
                lr = LogisticRegression(C=c, max_iter=5000).fit(Ztr, y[trn])
                oof[(k, c)][va] += lr.decision_function(Zva) / 3
        print("split done", sd, flush=True)
for (k, c), o in oof.items():
    sc = roc_auc_score(y, floor_rows(o, zone))
    np.save(R / f"_s202_oof_k{k}_c{c}.npy", o)
    print(f"k {k:3d} C {c}: OOF {sc:.6f} delta {sc - base:+.6f}", flush=True)
