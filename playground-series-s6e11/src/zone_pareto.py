"""Nested Pareto zero region: a row is floored if no training-fold positive (in the same
flag stratum) is at most as risky on BOTH velocity_score and merchant_risk_score, with margins."""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
from data_science_stuff.kaggle.cv import fold_assignment
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True); y = tr.is_fraud.values.astype(int)
p = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "results/oof_pool_v13b.parquet").set_index("id").loc[tr.id].pred.to_numpy()
U = lambda v: (rankdata(v) - .5) / len(v)
v, m = tr.velocity_score.values, tr.merchant_risk_score.values
nfl = (tr[FL].astype(int).sum(1) + (tr.cvv_retry_count > 0) + (tr.prior_disputes > 0)).values
def front_mask(vt, mt, vq, mq, dv, dm):
    # positive set (vt, mt); query safe if no positive with v' <= vq + dv and m' <= mq + dm
    o = np.argsort(vt); vs, ms = vt[o], np.minimum.accumulate(mt[o])  # min m among positives with v' <= vs
    idx = np.searchsorted(vs, vq + dv, side="right") - 1
    minm = np.where(idx >= 0, ms[np.clip(idx, 0, None)], np.inf)
    return minm > mq + dm
for strat in ["none", "clean", "nflags"]:
    for dv, dm in [(0, 0), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0)]:
        tot = []
        for seed in [42, 7, 13]:
            fold = fold_assignment(y, seed=seed); flag = np.zeros(len(y), bool); ups = 0
            for f in range(1, 6):
                t, va = fold != f, fold == f
                z = np.zeros(len(y), bool)
                groups = {"none": [np.ones(len(y), bool)],
                          "clean": [nfl == 0, nfl > 0],
                          "nflags": [nfl == k for k in range(0, 3)] + [nfl >= 3]}[strat]
                for g in groups:
                    P = (y == 1) & t & g
                    if P.sum() == 0: continue
                    q = g & va
                    z[q] = front_mask(v[P], m[P], v[q], m[q], dv, dm)
                flag[va] = z[va]
                ups += roc_auc_score(y[va], U(p[va]) - 3 * z[va]) > roc_auc_score(y[va], p[va])
            tot.append((roc_auc_score(y, U(p) - 3 * flag) - roc_auc_score(y, p), ups, flag.sum(), y[flag].sum()))
        print(strat, dv, dm, " | ".join(f"{d:+.6f} {u}/5 n{n} pos{k}" for d, u, n, k in tot), flush=True)
