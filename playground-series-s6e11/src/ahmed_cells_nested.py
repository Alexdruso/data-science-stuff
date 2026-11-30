"""Nested check of ahmednourallah's zero-fraud cells (harvest 79) on top of v15_nz OOF.
Per outer fold: predicates' thresholds + purity + support read on the 4 training folds only, cells applied
to the held-out fold; rows parked below everything. Zones z_a / z_b use the public fixed edges (reported apart)."""
import itertools
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
from data_science_stuff.kaggle.cv import fold_assignment

tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
y = tr.is_fraud.values.astype(int); fold = fold_assignment(y)
p = pd.read_parquet("results/oof_pool_v15_nz.parquet").set_index("id").loc[tr.id].pred.to_numpy()
base = roc_auc_score(y, p); print("v15_nz", round(base, 6))
r, v = tr.merchant_risk_score.values, tr.velocity_score.values
nm = ~tr.is_new_merchant.astype(bool).values
clean = ((tr.cvv_retry_count == 0) & (tr.prior_disputes == 0) & ~tr[FL].astype(bool).any(axis=1)).values
ours = (r < 13.1) | (clean & (v <= 4.1) & (r < 34.8))
z_a = (r < 13.1) | ((v <= 4.1) & (r <= 20.0)) | (clean & (v <= 4.1) & (r <= 33.8)) | ((v <= 6.0) & (r <= 25.0) & nm)
z_b = ((r < 13.1) | ((v <= 4.1) & (r <= 21.5)) | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6))) | (
    clean & (((v <= 4.1) & (r <= 34.6)) | ((v <= 6.0) & (r <= 25.3)) | ((v <= 10.0) & (r <= 16.8))))
NUM = ['amount_usd', 'hours_since_last_txn', 'txn_count_last_24h', 'distance_from_home_km', 'card_age_months',
       'customer_age', 'account_balance_usd', 'cvv_retry_count', 'velocity_score', 'time_of_day_hour', 'day_of_week',
       'merchant_risk_score', 'prior_disputes']
CATS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
ZF = ['cvv_retry_count', 'prior_disputes'] + list(FL)


def park(mask):
    s = p.copy(); s[mask] = -1.0 - (1 - s[mask])  # below every other row, keeps internal order
    return roc_auc_score(y, s)


for MIN in (750, 1500):
    cells = np.zeros(len(y), bool)
    for k in range(1, 6):
        a, b = fold != k, fold == k
        preds = []
        for c in NUM:
            x = tr[c].values
            for q in (0.02, 0.05, 0.10, 0.20, 0.50):
                t = np.quantile(x[a], q); preds.append(x <= t)
                if q in (0.02, 0.10): preds.append(x > t)
        for c in CATS:
            x = tr[c].astype(str).values; vals, cnt = np.unique(x[a], return_counts=True)
            preds += [x == u for u in vals[cnt >= MIN]]
        for c in ZF:
            x = tr[c].astype(bool).values; preds += [~x, x]
        P = np.stack(preds); ya = y.astype(bool) & a
        hit = np.zeros(len(y), bool)
        for i, j in itertools.combinations_with_replacement(range(len(P)), 2):
            m = P[i] if i == j else (P[i] & P[j])
            if (m & a).sum() < MIN or (m & ya).any():
                continue
            hit |= m & b
        cells |= hit
    for nmk, z in (("ours Z1uZ3", ours), ("z_a|z_b", z_a | z_b)):
        print(f"MIN {MIN} {nmk:11s}: zones only {park(z) - base:+.6f} | +cells {park(z | cells) - base:+.6f} "
              f"| cells rows outside zone {int((cells & ~z).sum())}, positives among them {int(y[cells & ~z].sum())}", flush=True)
    print(f"  zone positives: ours {y[ours].sum()}, z_a|z_b {y[z_a | z_b].sum()} (public edges fit on all train)", flush=True)
