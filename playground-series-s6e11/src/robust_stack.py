"""S20-1: label-noise-robust (forward-corrected) LR stacker on the v15 cache.

P(y=1|x) = a + (1 - a - b) * sigmoid(w.x + c), objective 0.5|w|^2 + C * sum(nll) (sklearn's L2 LR when a=b=0).
Nested split seeds 7/13/99, non-zone fit, Z1uZ3 floored, scored like pool_add_nz.

    POOL_CACHE=results/pool_lab_v15.npz python src/robust_stack.py 0,0 0,0.05 0,0.15 0.002,0 0.002,0.1
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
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
C = 0.01


def fit(X: np.ndarray, yy: np.ndarray, a: float, b: float, w0: np.ndarray | None) -> np.ndarray:
    n, d = X.shape
    s = 1.0 - a - b

    def f(p: np.ndarray) -> tuple[float, np.ndarray]:
        w, c = p[:d], p[d]
        zz = X @ w + c
        sg = expit(zz)
        q = np.clip(a + s * sg, 1e-12, 1 - 1e-12)
        nll = -(yy * np.log(q) + (1 - yy) * np.log1p(-q)).sum()
        g = -(yy / q - (1 - yy) / (1 - q)) * s * sg * (1 - sg)
        grad = np.empty(d + 1)
        grad[:d] = w + C * (X.T @ g)
        grad[d] = C * g.sum()
        return 0.5 * w @ w + C * nll, grad

    p0 = np.zeros(d + 1) if w0 is None else w0
    r = minimize(f, p0, jac=True, method="L-BFGS-B", options={"maxiter": 3000, "gtol": 1e-6})
    return r.x


def run(a: float, b: float) -> np.ndarray:
    oof = np.zeros(len(y))
    for sd in (7, 13, 99):
        for trn_all, va in StratifiedKFold(5, shuffle=True, random_state=sd).split(Xo, y):
            trn = trn_all[~zone[trn_all]]
            p = fit(Xo[trn], y[trn], a, b, None)
            oof[va] += (Xo[va] @ p[:-1] + p[-1]) / 3
    return oof


base = float(os.environ.get("NZ_BASE", 0.952852))
res = {}
for arg in sys.argv[1:]:
    a, b = map(float, arg.split(","))
    o = run(a, b)
    res[arg] = o
    np.save(R / f"_s201_oof_{arg}.npy", o)
    sc = roc_auc_score(y, floor_rows(o, zone))
    print(f"a {a} b {b}: OOF {sc:.6f}  delta {sc - base:+.6f}", flush=True)
