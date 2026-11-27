"""S17-2: smooth GA2M member = L2 logistic regression on cubic B-spline bases of every numeric field,
tensor-product splines for the pairs of the top drivers, one-hot categoricals/flags. 5-fold community split.

    python src/ga2m_leg.py OUTDIR C [C ...]
"""
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import SplineTransformer, StandardScaler

from data_science_stuff.kaggle.cv import fold_assignment

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
Cs = [float(c) for c in sys.argv[2:]] or [0.1]
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
te = pd.read_csv("data/test.csv").sort_values("id").reset_index(drop=True)
y = tr.is_fraud.values.astype(int)
NUM = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months",
       "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour",
       "day_of_week", "merchant_risk_score", "prior_disputes"]
LOG = {"amount_usd", "distance_from_home_km", "account_balance_usd", "hours_since_last_txn"}
TOP = ["merchant_risk_score", "velocity_score", "txn_count_last_24h", "amount_usd"]
CAT = ["merchant_category", "card_type", "auth_method", "channel", "device_type", "is_foreign_transaction",
       "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch",
       "is_ai_generated_scam_attempt"]
allx = pd.concat([tr, te], ignore_index=True)
blocks, tb = [], {}
for c in NUM:
    x = allx[c].astype(float).values
    x = np.log1p(np.maximum(x, 0)) if c in LOG else x
    nk = min(10, allx[c].nunique())
    if nk < 4:
        B = pd.get_dummies(allx[c].astype(str)).values.astype(np.float32)
    else:
        st = SplineTransformer(n_knots=nk, degree=3, knots="quantile", extrapolation="constant")
        B = st.fit_transform(x[:, None]).astype(np.float32)
    blocks.append(B)
    if c in TOP:
        st6 = SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="constant")
        tb[c] = st6.fit_transform(x[:, None]).astype(np.float32)
for a, b in combinations(TOP, 2):
    blocks.append((tb[a][:, :, None] * tb[b][:, None, :]).reshape(len(allx), -1))
for c in CAT:
    blocks.append(pd.get_dummies(allx[c].astype(str)).values.astype(np.float32))
X = np.hstack(blocks).astype(np.float32)
X = StandardScaler().fit_transform(X).astype(np.float32)
print("features", X.shape, flush=True)
Xtr, Xte = X[: len(tr)], X[len(tr):]
fold = fold_assignment(y, seed=42)
for C in Cs:
    oof, test = np.zeros(len(tr)), np.zeros(len(te))
    for f in range(1, 6):
        t0 = time.time()
        va = fold == f
        m = LogisticRegression(C=C, max_iter=400, tol=1e-5)
        m.fit(Xtr[~va], y[~va])
        oof[va] = m.decision_function(Xtr[va])
        test += m.decision_function(Xte) / 5
        print(f"C {C} fold {f}: AUC {roc_auc_score(y[va], oof[va]):.5f} | {time.time() - t0:.0f}s", flush=True)
    print(f"C {C}: OOF AUC {roc_auc_score(y, oof):.5f}", flush=True)
    np.save(out / f"ga2m_C{C}_oof.npy", oof); np.save(out / f"ga2m_C{C}_test.npy", test)
