import sys
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata
from scipy.special import logit
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from data_science_stuff.kaggle.stacking import floor_rows
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True); y = tr.is_fraud.values.astype(int)
L = lambda n: pd.read_parquet(f"results/oof_{n}.parquet").set_index("id").loc[tr.id].pred.values
RL = lambda v: logit((rankdata(v) - .5) / len(v))
A = L("pool_v15_nz")
nfl = 0
srt = np.sort(A); 
zone = A <= srt[15311]  # floored rows (15,312) are the lowest
print("zone rows", zone.sum(), "positives in zone", y[zone].sum())
cands = {"v14d_nz": L("pool_v14d_nz")}
for nm, f in [("fortress", "ext/ds42_conv/am_cv_fortress_0952563_oof.npy"), ("sameer", "ext/ko36_conv/sameer_wide_oof.npy")]:
    P = np.load(f); print(nm, "solo", roc_auc_score(y, P), "corr", np.corrcoef(RL(P), RL(A))[0, 1])
    for w in (0.2, 0.35, 0.5, 1.0):
        cands[f"{nm} w{w}"] = floor_rows((1 - w) * RL(A) / RL(A).std() + w * RL(P) / RL(P).std(), zone)
rng = np.random.default_rng(0); pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
Bs = [np.r_[rng.choice(pi, len(pi)), rng.choice(ni, len(ni))] for _ in range(100)]
a0 = roc_auc_score(y, A)
aB = [roc_auc_score(y[i], A[i]) for i in Bs]
for k, b in cands.items():
    d = np.array([roc_auc_score(y[i], b[i]) - aa for i, aa in zip(Bs, aB)])
    delta = a0 - roc_auc_score(y, b); s = d.std() * np.sqrt(len(y) / 240000)
    gain = s * norm.pdf(delta / s) - delta * norm.cdf(-delta / s)
    print(f"{k:18s} delta {-delta:+.6f} sd_priv {s:.6f} E[max]-E[A] {gain:+.6f}", flush=True)
