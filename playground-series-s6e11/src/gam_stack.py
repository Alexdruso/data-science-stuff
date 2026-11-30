"""S20-4: GAM stacker = linear rank-logit members + cubic B-spline basis on the top-20 |coef| members
(selected inside each nested training split). v15 cache, non-zone fit, Z1uZ3 floor.

    POOL_CACHE=results/pool_lab_v15.npz python src/gam_stack.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import SplineTransformer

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
CS = [0.01, 0.003]
TOP = 20
oof = {c: np.zeros(len(y)) for c in CS}
ctl = np.zeros(len(y))
for sd in (7, 13, 99):
    for trn_all, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(Xo, y):
        trn = trn_all[~zone[trn_all]]
        lr0 = LogisticRegression(C=0.01, max_iter=5000).fit(Xo[trn], y[trn])
        ctl[va] += lr0.decision_function(Xo[va]) / 3
        top = np.argsort(-np.abs(lr0.coef_[0]))[:TOP]
        st = SplineTransformer(n_knots=5, degree=3, knots="quantile", include_bias=False).fit(Xo[trn][::5][:, top])
        Atr = np.hstack([Xo[trn], st.transform(Xo[trn][:, top])])
        Ava = np.hstack([Xo[va], st.transform(Xo[va][:, top])])
        for c in CS:
            oof[c][va] += LogisticRegression(C=c, max_iter=5000).fit(Atr, y[trn]).decision_function(Ava) / 3
        print("split", sd, flush=True)
sc0 = roc_auc_score(y, floor_rows(ctl, zone))
print(f"control (linear, this run) {sc0:.6f} delta {sc0 - base:+.6f}", flush=True)
for c, o in oof.items():
    sc = roc_auc_score(y, floor_rows(o, zone))
    np.save(R / f"_s204_oof_c{c}.npy", o)
    print(f"GAM C {c}: OOF {sc:.6f} delta {sc - base:+.6f} vs control {sc - sc0:+.6f}", flush=True)
