"""PR-23: naive-Bayes log-likelihood ratios for the conditionally independent block B.

For each fold and each B field, a 1-D LightGBM (8 leaves, early-stopped on an inner 15% split of
fold-train) gives logit P(y | x_j); minus the fold-train prior logit this is log P(x_j|1)/P(x_j|0).
The B term is the sum over B. Fold-honest: fit on fold-train only; test = mean of the 5 fold fits.

    python src/nb_block.py            -> results/_nbB/f{k}_{val,test}.npy, results/_nbB/terms_f{k}.npy
"""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_COLS, TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment

DATA = Path(__file__).parent.parent / "data"
OUT = Path(__file__).parent.parent / "results" / "_nbB"
B = ["distance_from_home_km", "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
     "time_of_day_hour", "day_of_week", "prior_disputes", "card_type", "auth_method", "device_type",
     "is_new_merchant", "used_vpn"]


def col(df: pl.DataFrame, c: str, cats: dict[str, list[str]]) -> np.ndarray:
    if c in CAT_COLS:
        return df[c].replace_strict(cats[c], list(range(len(cats[c]))), default=-1).cast(pl.Float64).to_numpy()
    return df[c].cast(pl.Float64).to_numpy()


def main() -> None:
    tr = build_features(pl.read_csv(DATA / "train.csv"))
    te = build_features(pl.read_csv(DATA / "test.csv"))
    y = tr[TARGET].to_numpy()
    folds = fold_assignment(y)
    cats = {c: sorted(tr[c].unique().to_list()) for c in CAT_COLS}
    OUT.mkdir(parents=True, exist_ok=True)
    oof = np.zeros(len(tr))
    for k in range(1, 6):
        tri, vai = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        prior = np.log(y[tri].mean() / (1 - y[tri].mean()))
        tv, tt = np.zeros((len(vai), len(B))), np.zeros((len(te), len(B)))
        for j, c in enumerate(B):
            x, xt = col(tr, c, cats)[:, None], col(te, c, cats)[:, None]
            a, b = train_test_split(tri, test_size=0.15, stratify=y[tri], random_state=k)
            m = lgb.LGBMClassifier(n_estimators=3000, num_leaves=8, learning_rate=0.02, min_child_samples=200,
                                   max_bin=1023, verbose=-1, n_jobs=4)
            m.fit(x[a], y[a], eval_set=[(x[b], y[b])], callbacks=[lgb.early_stopping(200, verbose=False)],
                  categorical_feature=[0] if c in CAT_COLS else "auto")
            tv[:, j] = m.predict(x[vai], raw_score=True) - prior
            tt[:, j] = m.predict(xt, raw_score=True) - prior
        np.save(OUT / f"terms_f{k}.npy", tv)
        np.save(OUT / f"f{k}_val.npy", tv.sum(1))
        np.save(OUT / f"f{k}_test.npy", tt.sum(1))
        oof[vai] = tv.sum(1)
        print(f"fold {k}: B-term auc {roc_auc_score(y[vai], tv.sum(1)):.5f}; per field "
              + " ".join(f"{c[:6]}={roc_auc_score(y[vai], tv[:, j]):.3f}" for j, c in enumerate(B)), flush=True)
    print(f"OOF B-term auc {roc_auc_score(y, oof):.5f}", flush=True)


if __name__ == "__main__":
    main()
