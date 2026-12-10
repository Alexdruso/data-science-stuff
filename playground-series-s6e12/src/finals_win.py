"""Finals analysis: P(beat the public pack on private) for candidates and finals pairs.

Pack proxies: the super-bank nested stack (341 public members, what most public stacks resemble) and our public-only
pool_v2. Private split simulated by stratified bootstrap draws of n_private OOF rows (paired across files).
    python src/finals_win.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data_science_stuff.kaggle.compare import finals_hedge_value, oof_test_corr_drift
from data_science_stuff.kaggle.stacking import rank_logit

R = Path(__file__).resolve().parent.parent / "results"
SB = Path(__file__).resolve().parent.parent / "data" / "public_oof5" / "superbank_v2" / "stack"
z = np.load(R / "pool_v6.npz")
y, ids = z["y"], z["ids"]


def load(name):
    o = pd.read_parquet(R / f"oof_{name}.parquet").set_index("id").loc[ids, "pred"].to_numpy()
    t = pd.read_parquet(R / f"test_{name}.parquet")
    return o, t.sort_values("id")["pred"].to_numpy()


def zs(v):
    r = rank_logit(v.astype(np.float64))
    return (r - r.mean()) / r.std()


C = {n: load(n) for n in ["pool_v6", "pool_v5pf", "pool_v4", "pool_v2"]}
C["pack_superbank"] = (np.load(SB / "stack_oof_logit.npy"), np.load(SB / "stack_test_logit.npy"))
own_o = np.mean([zs(load(n)[0]) for n in ["lm_bpe_ep8", "lm_bpe_desc", "lm_bpe_asc"]], 0)
own_t = np.mean([zs(load(n)[1]) for n in ["lm_bpe_ep8", "lm_bpe_desc", "lm_bpe_asc"]], 0)
for w in (0.1, 0.2, 0.35):
    C[f"v6+own{w}"] = (zs(C["pool_v6"][0]) + w * own_o, zs(C["pool_v6"][1]) + w * own_t)
# anti-consensus tilt: push v6 away from the public pack along their difference
for w in (0.5, 1.0):
    C[f"v6_away{w}"] = (zs(C["pool_v6"][0]) + w * (zs(C["pool_v6"][0]) - zs(C["pack_superbank"][0])),
                        zs(C["pool_v6"][1]) + w * (zs(C["pool_v6"][1]) - zs(C["pack_superbank"][1])))
names = list(C)
n_priv = int(0.8 * 299867)
rng = np.random.default_rng(0)
pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
npos = int(round(n_priv * y.mean()))
B = 300
A = np.zeros((B, len(names)))
for i in range(B):
    idx = np.r_[rng.choice(pos, npos), rng.choice(neg, n_priv - npos)]
    for j, n in enumerate(names):
        A[i, j] = roc_auc_score(y[idx], C[n][0][idx])
full = {n: roc_auc_score(y, C[n][0]) for n in names}
pack = A[:, [names.index("pack_superbank"), names.index("pool_v2")]].max(1)
print(f"{'candidate':16s} {'OOF':>9s} {'corr_pack':>9s} {'P>pack':>7s} {'E[d] vs pack':>12s} {'drift':>8s}")
for j, n in enumerate(names):
    cp = np.corrcoef(zs(C[n][0]), zs(C["pack_superbank"][0]))[0, 1]
    co = np.corrcoef(zs(C[n][0]), zs(C["pool_v6"][0]))[0, 1]
    ct = np.corrcoef(zs(C[n][1]), zs(C["pool_v6"][1]))[0, 1]
    print(f"{n:16s} {full[n]:.6f} {cp:9.5f} {np.mean(A[:, j] > pack):7.3f} {np.mean(A[:, j] - pack):+12.6f} {ct - co:+8.4f}")
print("\npairs with pool_v6 as #1:  P(max(A,B) > pack)   hedge E[max]-E[A]")
j6 = names.index("pool_v6")
for n in names:
    if n in ("pool_v6", "pack_superbank", "pool_v2"):
        continue
    jb = names.index(n)
    h = finals_hedge_value(y, C["pool_v6"][0], C[n][0], n_private=n_priv, n_boot=50)
    print(f"  v6 + {n:14s} {np.mean(np.maximum(A[:, j6], A[:, jb]) > pack):.3f}   {h}")
