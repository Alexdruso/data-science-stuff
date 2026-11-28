"""S18-6: class-conditional Gaussian-copula generative member. Per fold and class: 1-D smoothed histogram densities of
every column (numerics in 64 quantile bins, categoricals/bools by value) = the naive-Bayes part, plus a Gaussian copula
on the normal scores of the numerics (and bools) with a class-specific correlation matrix (shrunk). Score = log-prior
ratio + NB terms + log copula-density ratio. A structured generative model between NB (independence) and the LM (full
joint).   python src/copula_leg.py ARM"""
import sys, time
from pathlib import Path
import numpy as np, polars as pl
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
from features import BOOL_COLS, CAT_COLS, NUM_COLS, TARGET, build_features
from data_science_stuff.kaggle.cv import fold_assignment
ARMS = {"cop_s1": 0.1, "cop_s3": 0.3}  # correlation shrinkage toward identity
arm = sys.argv[1]; LAM = ARMS[arm]
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None)).to_pandas()
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None)).to_pandas()
y = tr[TARGET].values.astype(int); folds = fold_assignment(y)
n = len(tr)
codes = {}
for c in NUM_COLS:
    edges = np.unique(np.quantile(np.concatenate([tr[c].values, te[c].values]), np.linspace(0, 1, 65)[1:-1]))
    codes[c] = np.searchsorted(edges, np.concatenate([tr[c].values, te[c].values]))
for c in list(CAT_COLS) + list(BOOL_COLS):
    v = np.concatenate([tr[c].astype(str).values, te[c].astype(str).values]); _, codes[c] = np.unique(v, return_inverse=True)
COP = list(NUM_COLS) + list(BOOL_COLS)
xc = np.column_stack([np.concatenate([tr[c].values, te[c].values]).astype(float) for c in COP])
oof, test = np.zeros(n), np.zeros(len(te))
for k in range(1, 6):
    t0 = time.time(); a = np.where(folds != k)[0]; b = np.where(folds == k)[0]; ev = np.concatenate([b, n + np.arange(len(te))])
    s = np.full(len(ev), np.log(y[a].mean() / (1 - y[a].mean())))
    for c, cd in codes.items():  # NB terms
        K = cd.max() + 1
        h1 = np.bincount(cd[a][y[a] == 1], minlength=K) + 0.5; h0 = np.bincount(cd[a][y[a] == 0], minlength=K) + 0.5
        s += np.log(h1 / h1.sum())[cd[ev]] - np.log(h0 / h0.sum())[cd[ev]]
    for cls, sign in ((1, 1.0), (0, -1.0)):  # copula terms, normal scores under each class's own marginals
        r = a[y[a] == cls]
        Z = np.empty((len(ev), len(COP))); Zr = np.empty((len(r), len(COP)))
        for j in range(len(COP)):
            srt = np.sort(xc[r, j] + 1e-9 * np.random.default_rng(j).standard_normal(len(r)))
            f = lambda v: norm.ppf((np.searchsorted(srt, v, side="right") + 0.5) / (len(srt) + 1))  # noqa: E731
            Zr[:, j] = f(xc[r, j]); Z[:, j] = f(xc[ev, j])
        R = np.corrcoef(Zr.T); R = (1 - LAM) * R + LAM * np.eye(len(COP)); Ri = np.linalg.inv(R)
        q = np.einsum("ij,jk,ik->i", Z, Ri - np.eye(len(COP)), Z)
        s += sign * (-0.5 * np.linalg.slogdet(R)[1] - 0.5 * q)
    oof[b] = s[: len(b)]; test += s[len(b):] / 5
    print(f"{arm} fold {k}: {roc_auc_score(y[b], oof[b]):.5f} | {time.time() - t0:.0f}s", flush=True)
print(f"{arm} OOF {roc_auc_score(y, oof):.5f}", flush=True)
out = Path(__file__).parent.parent / "ext" / "own_copula"; out.mkdir(parents=True, exist_ok=True)
np.save(out / f"{arm}_oof.npy", oof); np.save(out / f"{arm}_test.npy", test)
