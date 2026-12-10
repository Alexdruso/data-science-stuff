"""Students on the simulated world (data/sim_aot): the real baselines' recipes, same 5-fold scheme.

Real anchors (same recipes): LR one-hot 0.83105, LGBM baseline 0.83553, best single ~0.8370, pool_v6 0.837848.
    python src/sim_students.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from baseline import LGBM_PARAMS

root = Path(__file__).resolve().parent.parent
D = root / "data" / "sim_aot"
codes, y, bay = np.load(D / "codes.npy"), np.load(D / "y.npy"), np.load(D / "bayes.npy")
tr = pd.read_csv(root / "data" / "train.csv", nrows=5)
cols = [c for c in tr.columns if c not in ("id", "attrition")]
catc = [j for j, c in enumerate(cols) if tr[c].dtype == object or tr[c].dtype == bool]
X = pd.DataFrame(codes, columns=cols)
for j in catc:
    X[cols[j]] = X[cols[j]].astype("category")
print(f"Bayes AUC {roc_auc_score(y, bay):.5f}", flush=True)
oof_l, oof_r = np.zeros(len(y)), np.zeros(len(y))
numc = [c for j, c in enumerate(cols) if j not in catc]
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y), 1):
    m = LGBMClassifier(**{**LGBM_PARAMS, "verbose": -1, "device_type": "cpu", "n_jobs": 8})
    m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    oof_l[b] = m.predict_proba(X.iloc[b])[:, 1]
    ohe = OneHotEncoder(handle_unknown="ignore").fit(X.iloc[a][[cols[j] for j in catc]].astype(str))
    sc = StandardScaler().fit(X.iloc[a][numc])
    def mat(i):
        from scipy.sparse import hstack, csr_matrix
        return hstack([csr_matrix(sc.transform(X.iloc[i][numc])), ohe.transform(X.iloc[i][[cols[j] for j in catc]].astype(str))]).tocsr()
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(mat(a), y[a])
    oof_r[b] = lr.decision_function(mat(b))
    print(f"fold {k}: LGBM {roc_auc_score(y[b], oof_l[b]):.5f}  LR {roc_auc_score(y[b], oof_r[b]):.5f}  "
          f"Bayes {roc_auc_score(y[b], bay[b]):.5f}", flush=True)
print(f"OOF  LGBM {roc_auc_score(y, oof_l):.5f}  LR {roc_auc_score(y, oof_r):.5f}  Bayes {roc_auc_score(y, bay):.5f}")
np.save(D / "oof_lgbm.npy", oof_l); np.save(D / "oof_lr.npy", oof_r)
