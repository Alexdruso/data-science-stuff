"""S19-1: low-region specialist base learner. Per outer fold: in-fold base LightGBM (cross-fitted on two halves of
fold-train for honest training-row scores), region R = base < q85 of fold-train, specialist LightGBM fit on fold-train
rows in R. Saves spec_comp (R ranked by specialist, rest above by base) and spec_all (specialist on every row).
    python src/region_specialist.py"""
import os, sys, time
from pathlib import Path
import numpy as np, polars as pl, lightgbm as lgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_COLS, RAW_COLS, TARGET, build_features
from data_science_stuff.kaggle.cv import fold_assignment

Q = float(os.environ.get("Q", 0.85))
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None))
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None))
y = tr[TARGET].to_numpy().astype(int); folds = fold_assignment(y)
X, Xt = tr.select(RAW_COLS).to_pandas(), te.select(RAW_COLS).to_pandas()
for c in CAT_COLS:
    X[c] = X[c].astype("category"); Xt[c] = Xt[c].astype(X[c].dtype)
NT = int(os.environ.get("NTHREAD", 4))
PB = dict(objective="binary", num_leaves=4, learning_rate=0.05, min_data_in_leaf=200, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, seed=0, verbose=-1, num_threads=NT)
PS = dict(PB, num_leaves=8, learning_rate=0.03)


def fit(p, Xa, ya, n):
    return lgb.train(p, lgb.Dataset(Xa, ya), n)


def comp(base, spec, inR):
    """R rows ranked by specialist in [0, 1), the rest by base in [1, 2)."""
    s = np.empty(len(base))
    s[inR] = rankdata(spec[inR]) / (inR.sum() + 1)
    s[~inR] = 1 + rankdata(base[~inR]) / ((~inR).sum() + 1)
    return s


oof_c, oof_a = np.zeros(len(y)), np.zeros(len(y))
tst_c, tst_a = np.zeros(len(Xt)), np.zeros(len(Xt))
for k in range(1, 6):
    t0 = time.time(); ia, ib = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
    cf = np.zeros(len(ia))
    for h, (u, w) in enumerate(StratifiedKFold(2, shuffle=True, random_state=k).split(ia, y[ia])):
        cf[w] = fit(PB, X.iloc[ia[u]], y[ia[u]], 800).predict(X.iloc[ia[w]], raw_score=True)
    base = fit(PB, X.iloc[ia], y[ia], 800)
    thr = np.quantile(cf, Q); R = cf < thr
    spec = fit(PS, X.iloc[ia[R]], y[ia[R]], 1000)
    bv, bt = base.predict(X.iloc[ib], raw_score=True), base.predict(Xt, raw_score=True)
    sv, st = spec.predict(X.iloc[ib], raw_score=True), spec.predict(Xt, raw_score=True)
    rv, rt = bv < thr, bt < thr
    oof_c[ib] = comp(bv, sv, rv); oof_a[ib] = sv
    tst_c += rankdata(comp(bt, st, rt)) / len(Xt) / 5; tst_a += st / 5
    yb = y[ib]
    print(f"fold {k}: R train {R.mean():.3f} pos {y[ia[R]].sum()} | val in R {rv.mean():.3f} pos {yb[rv].sum()} | "
          f"AUC in R base {roc_auc_score(yb[rv], bv[rv]):.5f} spec {roc_auc_score(yb[rv], sv[rv]):.5f} | "
          f"comp {roc_auc_score(yb, oof_c[ib]):.5f} base {roc_auc_score(yb, bv):.5f} | {time.time() - t0:.0f}s", flush=True)
print(f"OOF spec_comp {roc_auc_score(y, oof_c):.5f} spec_all {roc_auc_score(y, oof_a):.5f}", flush=True)
out = Path(__file__).parent.parent / "ext" / "own_regspec"; out.mkdir(parents=True, exist_ok=True)
np.save(out / "spec_comp_oof.npy", oof_c); np.save(out / "spec_comp_test.npy", tst_c)
np.save(out / "spec_all_oof.npy", oof_a); np.save(out / "spec_all_test.npy", tst_a)
