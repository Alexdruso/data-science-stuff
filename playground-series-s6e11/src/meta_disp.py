"""S17-3: member-dispersion meta features in the v15 nz stack (std of standardized member rank-logits, and std x mean)."""
import sys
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
Zs = (X - X.mean(0)) / X.std(0)
mu, sd = Zs.mean(1), Zs.std(1)
std = lambda a: (a - a.mean()) / a.std()
arms = {"base": X, "sd": np.column_stack([X, std(sd)]), "sd+sdxmu": np.column_stack([X, std(sd), std(sd) * std(mu)]),
        "logsd+sdxmu": np.column_stack([X, std(np.log(sd)), std(np.log(sd)) * std(mu)])}
print("corr(sd, y-free mu)", np.corrcoef(sd, mu)[0, 1], flush=True)
for name, A in arms.items():
    oof = np.zeros(len(y))
    for s in (7, 13, 99):
        for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(A, y):
            a = a[~zone[a]]
            lr = LogisticRegression(C=0.01, max_iter=5000).fit(A[a], y[a])
            oof[b] += lr.decision_function(A[b]) / 3
    print(f"{name}: {roc_auc_score(y, floor_rows(oof, zone)):.6f}", flush=True)
