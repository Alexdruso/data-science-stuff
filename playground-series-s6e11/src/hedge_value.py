"""Expected private gain of max(A, B) over A for candidate second finals B (normal approx; bootstrap sd scaled
from 700k OOF rows to the ~240k private rows)."""
import sys
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata
from scipy.special import logit
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True); y = tr.is_fraud.values.astype(int)
L = lambda n: pd.read_parquet(f"results/oof_{n}.parquet").set_index("id").loc[tr.id].pred.values
RL = lambda v: logit((rankdata(v) - .5) / len(v))
A = L("pool_v13b_nz")
cands = {"v14d_nz": L("pool_v14d_nz"), "v13b (no zone)": L("pool_v13b")}
lmm = np.mean([RL(np.load(f)) for f in ["ext/ds32lm/gpt2s2026/oof.npy"]], 0)
from data_science_stuff.kaggle.stacking import floor_rows
zone = L("pool_v13b_nz") < np.sort(L("pool_v13b_nz"))[35764]  # floored rows are the lowest 35,764
for w in (0.05, 0.1, 0.2):
    cands[f"ladder LM w{w}"] = floor_rows(RL(A) + w * (lmm - RL(A)), zone)
rng = np.random.default_rng(0); pi, ni = np.where(y == 1)[0], np.where(y == 0)[0]
B = [np.r_[rng.choice(pi, len(pi)), rng.choice(ni, len(ni))] for _ in range(100)]
a0 = roc_auc_score(y, A)
for k, b in cands.items():
    d = np.array([roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], A[i]) for i in B])
    delta = a0 - roc_auc_score(y, b); s = d.std() * np.sqrt(len(y) / 240000)
    gain = s * norm.pdf(delta / s) - delta * norm.cdf(-delta / s)
    print(f"{k:18s} delta {-delta:+.6f} sd_priv {s:.6f} E[max]-E[A] {gain:+.6f}", flush=True)
