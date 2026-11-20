"""Zone-floor screen: push public 'structural zero-fraud' zones below all other rows."""
import numpy as np, pandas as pd, sys
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

FL = ['is_new_merchant','is_foreign_transaction','used_vpn','ip_country_mismatch',
      'billing_shipping_mismatch','is_ai_generated_scam_attempt']

def zones(df):
    cl = ((df.cvv_retry_count == 0) & (df.prior_disputes == 0)
          & ~df[FL].astype(bool).any(axis=1)).to_numpy()
    v, m = df.velocity_score.to_numpy(), df.merchant_risk_score.to_numpy()
    z12 = (m < 13.1) | ((v <= 4.1) & (m <= 20))
    z34 = cl & (((v <= 4.1) & (m <= 33.8)) | ((v <= 6) & (m <= 25)))
    return z12, z34 & ~z12

def U(v): return (rankdata(v) - .5) / len(v)

if __name__ == "__main__":
    tr = pd.read_csv("data/train.csv").sort_values("id").reset_index(drop=True)
    y = tr.is_fraud.values
    z12, z34 = zones(tr)
    folds = None
    for f in sys.argv[1:]:
        o = pd.read_parquet(f).set_index("id").loc[tr.id]
        p = o.iloc[:, -1].to_numpy() if "pred" not in o else o.pred.to_numpy()
        post = U(p) - 3 * z12 - 1.5 * z34
        a0, a1 = roc_auc_score(y, p), roc_auc_score(y, post)
        # where do zone rows sit? fraction of positives outranked by the max zone row
        r = U(p)
        print(f"{f}: raw {a0:.6f} post {a1:.6f} delta {a1-a0:+.6f}; "
              f"zone rank pctl median {np.median(r[z12|z34]):.3f}; "
              f"positives below 95th pct of zone {np.mean(r[y==1] < np.quantile(r[z12|z34], .95)):.4f}")
