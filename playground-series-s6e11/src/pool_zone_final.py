"""Finals variant: nested LR stack fitted on non-zone rows (Z1 ∪ Z3) of a cached pool matrix,
zone rows floored on OOF and test. Writes results/{oof,test}_<out>.parquet + submissions/<out>.csv.

    python src/pool_zone_final.py results/pool_lab_v13b.npz pool_v13b_nz
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from zone_floor import FL
from features import build_features
from data_science_stuff.kaggle.predictions import save_predictions

def zone(df):
    v, m = df.velocity_score.values, df.merchant_risk_score.values
    cl = ((df.cvv_retry_count == 0) & (df.prior_disputes == 0) & ~df[FL].astype(bool).any(axis=1)).values
    return (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))

cache, out = sys.argv[1], sys.argv[2]
z = np.load(cache); Xo, Xt, y = z["Xo"], z["Xt"], z["y"].astype(int)
tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
te = pd.read_csv("data/test.csv").sort_values("id").reset_index(drop=True)
assert (tr.is_fraud.values == y).all() and len(te) == len(Xt)
zo, zt = zone(tr), zone(te)
oof, tst = np.zeros(len(y)), np.zeros(len(Xt))
for s in (7, 13, 99):
    for a, b in StratifiedKFold(5, shuffle=True, random_state=s).split(Xo, y):
        a = a[~zo[a]]
        lr = LogisticRegression(C=0.01, max_iter=5000).fit(Xo[a], y[a])
        oof[b] += lr.decision_function(Xo[b]) / 3
        tst += lr.decision_function(Xt) / 15
lo = oof.min() - 10  # floor: below every non-zone row, intra-zone order kept
oof_f = np.where(zo, oof - (oof.max() - lo), oof); tst_f = np.where(zt, tst - (tst.max() - (tst.min() - 10)), tst)
print(f"OOF raw {roc_auc_score(y, oof):.6f} floored {roc_auc_score(y, oof_f):.6f}; zone rows train {zo.sum()} test {zt.sum()}")
p_o, p_t = 1 / (1 + np.exp(-oof_f)), 1 / (1 + np.exp(-tst_f))
ids_tr = build_features(pl.read_csv("data/train.csv"))["id"].to_numpy(); ids_te = build_features(pl.read_csv("data/test.csv"))["id"].to_numpy()
assert (ids_tr == tr.id.values).all() and (ids_te == te.id.values).all()
pd.DataFrame({"id": tr.id, "pred": p_o}).to_parquet(f"results/oof_{out}.parquet")
pd.DataFrame({"id": te.id, "pred": p_t}).to_parquet(f"results/test_{out}.parquet")
ss = pd.read_csv("data/sample_submission.csv")
sub = pd.DataFrame({"id": te.id, "is_fraud": (rankdata(tst_f) - .5) / len(tst_f)}).set_index("id").loc[ss.id].reset_index()
sub.to_csv(f"submissions/{out}.csv", index=False)
ref = pd.read_parquet("results/test_pool_v13b.parquet").set_index("id").loc[te.id].pred.values
from scipy.stats import spearmanr
print("test Spearman vs pool_v13b:", spearmanr(ref, tst).correlation, "| non-zone rows:", spearmanr(ref[~zt], tst[~zt]).correlation)
