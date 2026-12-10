"""Screen: memorisation evidence as a Hamming-kernel LLR against the 5k original rows.

GReaT samples the label first and the fields given it, so fragments a fine-tuned GPT-2 memorised
from original rows should come from rows with the same label. For each row x:
    m_i = number of the 27 fields where x equals original row i exactly
    llr_beta = log sum_{i: y_i=1} exp(beta m_i) - log sum_{i: y_i=0} exp(beta m_i)
No train labels are used (honest on every fold). Also writes max-match stats.

    python src/hamming_orig.py -> results/_hamming/{feat}_{oof,test}.npy
"""
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score

from features import build_features, load_original

D = Path(__file__).resolve().parent.parent / "data"
OUT = Path(__file__).resolve().parent.parent / "results" / "_hamming"
OUT.mkdir(exist_ok=True)
T = "attrition"
tr = build_features(pl.read_csv(D / "train.csv")).to_pandas()
te = build_features(pl.read_csv(D / "test.csv")).to_pandas()
og = build_features(load_original(D)).to_pandas()
cols = [c for c in tr.columns if c not in ("id", T)]
codes = {}
allv = {c: {v: i for i, v in enumerate(pd_vals)} for c, pd_vals in
        ((c, sorted(set(tr[c].astype(str)) | set(te[c].astype(str)) | set(og[c].astype(str)))) for c in cols)}


def onehot(df):
    rows = np.repeat(np.arange(len(df)), len(cols))
    off, idx = 0, []
    for c in cols:
        idx.append(df[c].astype(str).map(allv[c]).to_numpy() + off)
        off += len(allv[c])
    idx = np.stack(idx, 1).ravel()
    return sp.csr_matrix((np.ones(len(idx), np.float32), (rows, idx)), shape=(len(df), off))


Ao = onehot(og).T.tocsc()
yo = og[T].to_numpy().astype(bool)
BETAS = [0.5, 1.0, 1.5, 2.0, 3.0]


def feats(df):
    A = onehot(df)
    out = {f"llr_b{b}": [] for b in BETAS} | {"maxm": [], "maxm_pos": [], "maxm_neg": []}
    for s in range(0, A.shape[0], 20000):
        M = (A[s:s + 20000] @ Ao).toarray()  # [chunk, 5000] match counts
        for b in BETAS:
            out[f"llr_b{b}"].append(logsumexp(b * M[:, yo], 1) - logsumexp(b * M[:, ~yo], 1))
        out["maxm"].append(M.max(1))
        out["maxm_pos"].append(M[:, yo].max(1))
        out["maxm_neg"].append(M[:, ~yo].max(1))
    return {k: np.concatenate(v).astype(np.float32) for k, v in out.items()}


ftr, fte = feats(tr), feats(te)
y = tr[T].to_numpy()
for k in ftr:
    np.save(OUT / f"{k}_oof.npy", ftr[k])
    np.save(OUT / f"{k}_test.npy", fte[k])
    print(k, f"train AUC {roc_auc_score(y, ftr[k]):.5f}", flush=True)
d = ftr["maxm_pos"] - ftr["maxm_neg"]
np.save(OUT / "dmax_oof.npy", d); np.save(OUT / "dmax_test.npy", fte["maxm_pos"] - fte["maxm_neg"])
print("dmax", f"{roc_auc_score(y, d):.5f}", "maxm mean", ftr["maxm"].mean())
