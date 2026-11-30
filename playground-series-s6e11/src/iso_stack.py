"""S20-6: isotonic-logit member transform for the v15 stacker (fit inside each nested training split).

    POOL_CACHE=results/pool_lab_v15.npz python src/iso_stack.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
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
oof = {"iso": np.zeros(len(y)), "iso+rl": np.zeros(len(y))}
for sd in (7, 13, 99):
    for trn_all, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(Xo, y):
        trn = trn_all[~zone[trn_all]]
        Itr = np.empty((len(trn), Xo.shape[1]))
        Iva = np.empty((len(va), Xo.shape[1]))
        for j in range(Xo.shape[1]):
            ir = IsotonicRegression(y_min=1e-5, y_max=1 - 1e-5, out_of_bounds="clip").fit(Xo[trn, j], y[trn])
            Itr[:, j] = logit(ir.predict(Xo[trn, j]))
            Iva[:, j] = logit(ir.predict(Xo[va, j]))
        mu, sg = Itr.mean(0), Itr.std(0) + 1e-9
        Itr, Iva = (Itr - mu) / sg, (Iva - mu) / sg
        for arm, (A, B) in {"iso": (Itr, Iva), "iso+rl": (np.hstack([Xo[trn], Itr]), np.hstack([Xo[va], Iva]))}.items():
            oof[arm][va] += LogisticRegression(C=0.01, max_iter=5000).fit(A, y[trn]).decision_function(B) / 3
        print("split", sd, flush=True)
for arm, o in oof.items():
    sc = roc_auc_score(y, floor_rows(o, zone))
    print(f"{arm}: OOF {sc:.6f} delta {sc - base:+.6f}", flush=True)
