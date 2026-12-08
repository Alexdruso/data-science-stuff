"""PR-6: LM-boost leg — LightGBM on the raw fields starting from our LMs' log-odds (init_score).

    python src/lmboost_leg.py --lms lm_bpe_ep8 lm_bpe_desc lm_bpe_asc --name lmboost_v1

Base margin = mean of the given LM legs' log-odds (OOF on train rows, test means on test). Trees fit what the LMs miss.
Early stopping on an inner 10% of the fold's training rows (never the scored fold); test = mean over the 5 fold models.
"""

import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from cv_results import save_cv_result
from features import CAT_COLS, RAW_COLS, TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment
from data_science_stuff.kaggle.io import competition_dirs
from data_science_stuff.kaggle.predictions import load_predictions, save_predictions
from data_science_stuff.kaggle.stacking import logit

DATA_DIR, RESULTS_DIR, _ = competition_dirs(__file__)


def lo(v: np.ndarray) -> np.ndarray:
    return logit(v, eps=1e-7) if v.min() >= 0 and v.max() <= 1 else v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lms", nargs="+", default=["lm_bpe_ep8", "lm_bpe_desc", "lm_bpe_asc"])
    ap.add_argument("--name", default="lmboost_v1")
    ap.add_argument("--leaves", type=int, default=15)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    a = ap.parse_args()

    tr = build_features(pl.read_csv(DATA_DIR / "train.csv"))
    te = build_features(pl.read_csv(DATA_DIR / "test.csv"))
    y, ids, te_ids = tr[TARGET].to_numpy(), tr["id"].to_numpy(), te["id"].to_numpy()
    f = fold_assignment(y)
    bo, bt = np.zeros(len(y)), np.zeros(len(te_ids))
    for n in a.lms:
        bo += lo(load_predictions(RESULTS_DIR, n, ids)) / len(a.lms)
        bt += lo(load_predictions(RESULTS_DIR, n, te_ids, split="test")) / len(a.lms)
    print(f"base (mean of {len(a.lms)} LMs) OOF AUC {roc_auc_score(y, bo):.5f}", flush=True)

    X = tr.select(RAW_COLS).to_pandas()
    Xt = te.select(RAW_COLS).to_pandas()
    for c in CAT_COLS:
        cats = sorted(set(X[c].astype(str)) | set(Xt[c].astype(str)))
        X[c] = X[c].astype(str).astype("category").cat.set_categories(cats)
        Xt[c] = Xt[c].astype(str).astype("category").cat.set_categories(cats)
    prm = {"objective": "binary", "learning_rate": a.lr, "num_leaves": a.leaves, "min_data_in_leaf": 200,
           "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
           "max_bin": 255, "num_threads": a.threads, "verbose": -1, "seed": 42}
    oof, test, scores = np.zeros(len(y)), np.zeros(len(te_ids)), []
    for k in a.folds:
        tri, vai = np.where(f != k)[0], np.where(f == k)[0]
        rng = np.random.default_rng(k)
        inner = rng.random(len(tri)) < 0.1
        fi, ei = tri[~inner], tri[inner]
        from sklearn.linear_model import LogisticRegression
        pl_ = LogisticRegression(C=1e6).fit(bo[tri, None], y[tri])  # Platt on the fold's train rows
        a_, b_ = float(pl_.coef_[0, 0]), float(pl_.intercept_[0])
        bo_k, bt_k = a_ * bo + b_, a_ * bt + b_
        dtr = lgb.Dataset(X.iloc[fi], y[fi], init_score=bo_k[fi])
        dev = lgb.Dataset(X.iloc[ei], y[ei], init_score=bo_k[ei], reference=dtr)
        m = lgb.train(prm, dtr, 5000, valid_sets=[dev], callbacks=[lgb.early_stopping(200, verbose=False)])
        oof[vai] = bo_k[vai] + m.predict(X.iloc[vai], raw_score=True, num_iteration=m.best_iteration)
        test += (bt_k + m.predict(Xt, raw_score=True, num_iteration=m.best_iteration)) / len(a.folds)
        s = roc_auc_score(y[vai], oof[vai])
        scores.append(s)
        print(f"fold {k}: platt a={a_:.3f} b={b_:.3f}, {m.best_iteration} trees, val auc {s:.5f} (base {roc_auc_score(y[vai], bo[vai]):.5f})",
              flush=True)
    if len(a.folds) == 5:
        auc = float(roc_auc_score(y, oof))
        print(f"{a.name}: OOF {auc:.5f}")
        save_predictions(RESULTS_DIR, a.name, oof=oof, test=test, train_ids=ids, test_ids=te_ids, folds=f)
        np.save(RESULTS_DIR / f"{a.name}_oof.npy", oof)
        save_cv_result(RESULTS_DIR, a.name, scores, auc, metric_name="auc",
                       params={**prm, "lms": a.lms}, prereg="PR-6")


if __name__ == "__main__":
    main()
