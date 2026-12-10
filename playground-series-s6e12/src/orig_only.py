"""Screen: members fit ONLY on the 5k original rows (no train labels -> honest on every train fold).

Proxy for a zero-shot generator-replica scorer: if original-only evidence adds nothing to the pool, a
GPT-2 GReaT replica trained on the same 5k rows is unlikely to.

    python src/orig_only.py   -> results/_orig_only/{lr,hgb,knn}_{oof,test}.npy
"""
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import build_features, load_original

D = Path(__file__).resolve().parent.parent / "data"
OUT = Path(__file__).resolve().parent.parent / "results" / "_orig_only"
TARGET = "attrition"
tr = build_features(pl.read_csv(D / "train.csv")).to_pandas()
te = build_features(pl.read_csv(D / "test.csv")).to_pandas()
og = build_features(load_original(D)).to_pandas()
cols = [c for c in tr.columns if c not in ("id", TARGET)]
cat = [c for c in cols if tr[c].dtype == object or str(tr[c].dtype).startswith(("str", "cat"))]
num = [c for c in cols if c not in cat]
print("cat", cat)
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(og[cat])
sc = StandardScaler().fit(og[num])


def mat(df):
    return np.column_stack([sc.transform(df[num]), ohe.transform(df[cat])])


Xo, Xtr, Xte = mat(og), mat(tr), mat(te)
yo, y = og[TARGET].to_numpy(), tr[TARGET].to_numpy()
models = {
    "lr": LogisticRegression(C=0.1, max_iter=2000),
    "hgb": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=8, random_state=0),
    "knn": KNeighborsClassifier(n_neighbors=200, weights="distance", n_jobs=4),
}
for name, m in models.items():
    m.fit(Xo, yo)
    p = m.predict_proba(Xtr)[:, 1]
    np.save(OUT / f"{name}_oof.npy", p)
    np.save(OUT / f"{name}_test.npy", m.predict_proba(Xte)[:, 1])
    print(name, f"train AUC {roc_auc_score(y, p):.5f}", flush=True)
