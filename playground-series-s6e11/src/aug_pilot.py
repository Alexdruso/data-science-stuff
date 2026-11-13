"""PR-23 pilot: augment the fold-train positives by re-drawing a conditionally independent block of fields.

If a block B of fields is independent of the other fields given y (src/cond_indep.py), then
(x_rest, x_B') with x_B' taken from another positive row is an exact draw from P(x | y=1). Each
positive then yields k new positives. Arms on one fold (XGB d3, max_bin 2048, GPU):

    control   real rows
    dup       every positive repeated k extra times (same reweighting, no new information)
    aug       k extra copies of every positive with block B re-drawn from a random fold-train positive
    augneg    as aug, and the negatives get the same treatment once (keeps the classes symmetric)

aug - dup is the information the structure adds.

    python src/aug_pilot.py --fold 1 --k 3 --block distance_from_home_km,card_age_months,...
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_COLS, RAW_COLS, TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment

DATA = Path(__file__).parent.parent / "data"
OUT = Path(__file__).parent.parent / "results" / "_aug"


DEVICE = "cuda"


def redraw(X: pd.DataFrame, rows: np.ndarray, block: list[str], k: int, rng: np.random.Generator) -> pd.DataFrame:
    """k copies of X.iloc[rows], block columns taken jointly from random rows of the same set."""
    parts = []
    for _ in range(k):
        c = X.iloc[rows].reset_index(drop=True).copy()
        donor = X.iloc[rng.choice(rows, len(rows))].reset_index(drop=True)
        for b in block:
            c[b] = donor[b].to_numpy()
        parts.append(c)
    return pd.concat(parts, ignore_index=True)


def fit_eval(Xtr: pd.DataFrame, ytr: np.ndarray, Xva: pd.DataFrame, yva: np.ndarray, seed: int,
             ic: list[list[str]] | None = None) -> tuple[float, int, np.ndarray]:
    dtr = xgb.DMatrix(Xtr, ytr, enable_categorical=True)
    dva = xgb.DMatrix(Xva, yva, enable_categorical=True)
    p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": DEVICE,
         "max_depth": 3, "learning_rate": 0.05, "max_bin": 2048, "subsample": 0.8, "colsample_bytree": 0.8,
         "min_child_weight": 5, "seed": seed}
    if ic is not None:
        cols = list(Xtr.columns)
        p["interaction_constraints"] = str([[cols.index(c) for c in g] for g in ic])
    b = xgb.train(p, dtr, 3000, evals=[(dva, "va")], early_stopping_rounds=300, verbose_eval=False)
    pred = b.predict(dva, iteration_range=(0, b.best_iteration + 1))
    del dtr, dva
    return roc_auc_score(yva, pred), b.best_iteration, pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--block", required=True)
    ap.add_argument("--arms", default="control,dup,aug")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--drop", default="", help="comma list of fields to drop (zero-signal fields)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    block = a.block.split(",")
    global DEVICE
    DEVICE = a.device
    df = build_features(pl.read_csv(DATA / "train.csv"))
    y = df[TARGET].to_numpy()
    folds = fold_assignment(y, n_splits=5)
    keep = [c for c in RAW_COLS if c not in a.drop.split(",")]
    X = df.select(keep).to_pandas()
    block = [b for b in block if b in keep]
    for c in CAT_COLS:
        if c in X:
            X[c] = X[c].astype("category")
    tr, va = np.flatnonzero(folds != a.fold), np.flatnonzero(folds == a.fold)
    Xtr, ytr = X.iloc[tr].reset_index(drop=True), y[tr]
    pos = np.flatnonzero(ytr == 1)
    rng = np.random.default_rng(a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in a.arms.split(","):
        ic = None
        if arm in ("control", "ic"):
            Xa, ya = Xtr, ytr
            if arm == "ic":
                ic = [[c for c in keep if c not in block]] + [[b] for b in block]
        elif arm == "dup":
            Xa = pd.concat([Xtr] + [Xtr.iloc[pos]] * a.k, ignore_index=True)
            ya = np.concatenate([ytr, np.ones(len(pos) * a.k, dtype=ytr.dtype)])
        elif arm == "aug":
            Xa = pd.concat([Xtr, redraw(Xtr, pos, block, a.k, rng)], ignore_index=True)
            ya = np.concatenate([ytr, np.ones(len(pos) * a.k, dtype=ytr.dtype)])
        elif arm == "augneg":
            neg = np.flatnonzero(ytr == 0)
            Xn = redraw(Xtr, neg, block, 1, rng)
            Xa = pd.concat([Xtr, redraw(Xtr, pos, block, a.k, rng), Xn], ignore_index=True)
            ya = np.concatenate([ytr, np.ones(len(pos) * a.k, dtype=ytr.dtype), np.zeros(len(Xn), dtype=ytr.dtype)])
        else:
            raise ValueError(arm)
        for c in [c for c in CAT_COLS if c in Xa]:
            Xa[c] = pd.Categorical(Xa[c], categories=X[c].cat.categories)
        auc, it, pred = fit_eval(Xa, ya, X.iloc[va], y[va], a.seed, ic)
        np.save(OUT / f"f{a.fold}_{arm}_k{a.k}_s{a.seed}{a.tag}.npy", pred)
        print(f"fold {a.fold} arm {arm:8s} k {a.k} seed {a.seed} auc {auc:.5f} iters {it}", flush=True)


if __name__ == "__main__":
    main()
