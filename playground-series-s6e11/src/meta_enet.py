"""S17-7: elastic-net LR stacker on the v15 cache (nz fit + floor, nested seeds 7/13/99).   python src/meta_enet.py C L1R"""
import sys, time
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
C, l1r = float(sys.argv[1]), float(sys.argv[2])
mu, sd = X.mean(0), X.std(0); Xs = (X - mu) / sd  # saga needs scaled inputs; L2-equivalent C differs from lbfgs run
oof = np.zeros(len(y)); nz = []
t0 = time.time()
for s in (7, 13, 99):
    for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(Xs, y):
        a = a[~zone[a]]
        lr = LogisticRegression(C=C, l1_ratio=l1r, solver="saga", max_iter=300, tol=1e-4).fit(Xs[a], y[a])
        oof[b] += lr.decision_function(Xs[b]) / 3; nz.append(int((lr.coef_ != 0).sum()))
    print(f"seed {s} done {time.time() - t0:.0f}s nonzero {nz[-5:]}", flush=True)
print(f"C {C} l1r {l1r}: {roc_auc_score(y, floor_rows(oof, zone)):.6f} (base lbfgs L2 C.01 unscaled .952852)", flush=True)
