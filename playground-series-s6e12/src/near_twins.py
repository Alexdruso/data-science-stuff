"""Screen: labels of near-duplicate rows (agree on >= 27-d of the 27 fields), fold-honest.

For each drop set S (|S| = d), rows are keyed by the other 27-d fields. For an OOF row in fold k the
twins' labels come only from train rows outside fold k (test rows: all train rows). Features per d:
n_twins (train), pos_twins, and a smoothed twin log-odds. Also n_twins counted over train+test
(label-free density of near-copies).

    python src/near_twins.py --d 1 2
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

from features import build_features

from data_science_stuff.kaggle.cv import fold_assignment

ap = argparse.ArgumentParser()
ap.add_argument("--d", type=int, nargs="+", default=[1, 2])
a = ap.parse_args()
D = Path(__file__).resolve().parent.parent / "data"
OUT = Path(__file__).resolve().parent.parent / "results" / "_twins"
OUT.mkdir(exist_ok=True)
T = "attrition"
tr = build_features(pl.read_csv(D / "train.csv")).to_pandas()
te = build_features(pl.read_csv(D / "test.csv")).to_pandas()
cols = [c for c in tr.columns if c not in ("id", T)]
y = tr[T].to_numpy().astype(np.int64)
fold = fold_assignment(y)
ntr = len(tr)
allx = pd.concat([tr[cols], te[cols]], ignore_index=True)
codes = np.stack([pd.factorize(allx[c])[0] for c in cols], 1).astype(np.int64)
rng = np.random.default_rng(0)
mult = rng.integers(1, 2**61 - 1, size=len(cols), dtype=np.int64)
H = codes * mult  # per-field hash contributions (wraps mod 2^64, fine for keys)
full = H.sum(1)
K = int(fold.max())
for d in a.d:
    n_lab = np.zeros((ntr + len(te), K + 1))  # twins with labels from train rows of each fold (col k) / all
    n_pos = np.zeros((ntr + len(te), K + 1))
    n_all = np.zeros(ntr + len(te))
    for S in combinations(range(len(cols)), d):
        key = full - H[:, list(S)].sum(1)
        inv = pd.factorize(key)[0]
        G = inv.max() + 1
        cnt_all = np.bincount(inv, minlength=G)
        n_all += cnt_all[inv] - 1
        for k in range(1, K + 1):
            m = np.zeros(ntr + len(te), bool)
            m[:ntr] = fold == k
            c = np.bincount(inv[:ntr][fold == k], minlength=G)
            p = np.bincount(inv[:ntr][fold == k], weights=y[fold == k], minlength=G)
            n_lab[:, k] += c[inv] - m  # exclude self
            n_pos[:, k] += p[inv] - np.where(m[:ntr].tolist() + [False] * len(te), np.r_[y, np.zeros(len(te))], 0)
        print(f"d={d} S={S} done", flush=True) if S[-1] == len(cols) - 1 and len(S) == 1 else None
    # OOF rows: use twins from other folds; test rows: all folds
    tot_lab = n_lab[:, 1:].sum(1)
    tot_pos = n_pos[:, 1:].sum(1)
    own = np.zeros(ntr + len(te), np.int64)
    own[:ntr] = fold
    lab = tot_lab - np.where(own > 0, n_lab[np.arange(len(own)), own], 0)
    pos = tot_pos - np.where(own > 0, n_pos[np.arange(len(own)), own], 0)
    prior = y.mean()
    lo = np.log((pos + 5 * prior) / (lab - pos + 5 * (1 - prior)))
    for name, v in {"lab": lab, "lo": lo, "all": n_all}.items():
        np.save(OUT / f"d{d}_{name}_oof.npy", v[:ntr].astype(np.float32))
        np.save(OUT / f"d{d}_{name}_test.npy", v[ntr:].astype(np.float32))
    has = lab[:ntr] > 0
    print(f"d={d}: train rows with labelled twins {has.mean():.4f} (mean {lab[:ntr].mean():.3f}); "
          f"AUC lo {roc_auc_score(y, lo[:ntr]):.5f}; on rows with twins {roc_auc_score(y[has], lo[:ntr][has]) if has.sum() > 100 else float('nan'):.5f}; "
          f"test rows with twins {(lab[ntr:] > 0).mean():.4f}", flush=True)
