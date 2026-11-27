"""S17-1: soft, bounded distance-to-fraud-support penalty on a pooled OOF (nested, frontier refit per fold).

    python src/support_soft.py [results/oof_pool_v15_nz.parquet]
"""
import sys

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import roc_auc_score

from data_science_stuff.kaggle.cv import fold_assignment

FLAGS = ["cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction", "used_vpn",
         "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]

tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
y = tr.is_fraud.values.astype(int)
src = sys.argv[1] if len(sys.argv) > 1 else "results/oof_pool_v15_nz.parquet"
p = pd.read_parquet(src).set_index("id").loc[tr.id].pred.to_numpy()
p = np.clip(p, 1e-9, 1 - 1e-9) if p.min() >= 0 and p.max() <= 1 else 1 / (1 + np.exp(-p))
lp = logit(p)
m, v = tr.merchant_risk_score.values, tr.velocity_score.values
clean = (tr[FLAGS] == 0).all(axis=1).values


def distance(tmask: np.ndarray, q: np.ndarray) -> np.ndarray:
    pos = tmask & (y == 1)
    d = np.maximum(m[pos].min() - m[q], 0)
    vq, mq, cq = v[q], m[q], clean[q]
    for c in np.arange(2, 16, 2):
        for src_mask, elig in ((pos, vq <= c), (pos & clean, cq & (vq <= c))):
            obs = m[src_mask & (v <= c)]
            if len(obs) >= 20:
                d[elig] = np.maximum(d[elig], obs.min() - mq[elig])
    return d


base = roc_auc_score(y, p)
print(f"base {base:.6f}", flush=True)
D = {}
for seed in (42, 7, 13):
    fold = fold_assignment(y, seed=seed)
    d = np.zeros(len(y))
    for f in np.unique(fold):
        va = fold == f
        d[va] = distance(~va, va)
    D[seed] = d
    print(f"seed {seed}: rows d>0 {int((d > 0).sum())}, positives d>0 {int(y[d > 0].sum())}", flush=True)
for tau in (2, 5):
    for s in (0.25, 0.5, 1, 2):
        out = [roc_auc_score(y, lp - s * np.tanh(D[sd] / tau)) - base for sd in (42, 7, 13)]
        print(f"tau {tau} s {s}: " + " ".join(f"{o:+.6f}" for o in out), flush=True)
