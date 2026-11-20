"""Nested (edge refitted per fold) read of each zero-fraud zone on a pool OOF."""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
from data_science_stuff.kaggle.cv import fold_assignment

oof = sys.argv[1] if len(sys.argv) > 1 else "results/oof_pool_v13b.parquet"
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True); y = tr.is_fraud.values.astype(int)
p = pd.read_parquet(oof).set_index("id").loc[tr.id].pred.to_numpy()
U = lambda v: (rankdata(v) - .5) / len(v)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
cl = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
ZD = {"Z1": np.ones(len(y), bool), "Z2": v <= 4.1, "Z3": cl & (v <= 4.1), "Z4": cl & (v <= 6)}
pos = y == 1
for seed in [42, 7, 13]:
    fold = fold_assignment(y, seed=seed)
    res = {}
    for combo in [["Z1"], ["Z1", "Z3"], ["Z1", "Z2", "Z3", "Z4"]]:
        flag = np.zeros(len(y), bool); ups = 0
        for f in range(1, 6):
            t, va = fold != f, fold == f
            z = np.zeros(len(y), bool)
            for zn in combo:
                edge = m[pos & t & ZD[zn]].min()
                z |= ZD[zn] & (m < edge)
            flag[va] = z[va]
            d = roc_auc_score(y[va], U(p[va]) - 3 * z[va]) - roc_auc_score(y[va], p[va]); ups += d > 0
        res["+".join(combo)] = (roc_auc_score(y, U(p) - 3 * flag) - roc_auc_score(y, p), ups, y[flag].sum())
    print(seed, {k: (f"{a:+.6f}", u, pf) for k, (a, u, pf) in res.items()})
