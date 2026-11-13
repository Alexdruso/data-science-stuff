"""Which fields are independent of all other fields *within each class*?

For every field, LightGBM predicts it from the other 23 fields inside the train positives (all ~11.7k)
and inside an equal-size random sample of negatives (3-fold cross-fitted). Score = R^2 for numerics,
log-loss gain over the marginal (nats) for categoricals/booleans. A field with score ~0 in both classes
is conditionally independent of the rest given y, so its value can be resampled from its
class-conditional marginal to augment the positives (src/aug_pilot.py).

    python src/cond_indep.py
"""

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import log_loss, r2_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).parent))
from features import BOOL_COLS, CAT_COLS, NUM_COLS, RAW_COLS, TARGET, build_features

DATA = Path(__file__).parent.parent / "data"


def to_matrix(df: pl.DataFrame) -> np.ndarray:
    out = []
    for c in RAW_COLS:
        s = df[c]
        if c in CAT_COLS:
            s = s.cast(pl.Categorical).to_physical()
        out.append(s.cast(pl.Float64).to_numpy())
    return np.column_stack(out)


def score_field(X: np.ndarray, j: int, discrete: bool, seed: int = 0) -> float:
    others = np.delete(X, j, axis=1)
    t = X[:, j]
    cat_idx = [i for i, c in enumerate([c for k, c in enumerate(RAW_COLS) if k != j]) if c in CAT_COLS]
    if discrete:
        _, t = np.unique(t, return_inverse=True)
        k = t.max() + 1
        pred = np.zeros((len(t), k))
        for tr, va in KFold(3, shuffle=True, random_state=seed).split(X):
            m = lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=50,
                                   verbose=-1, n_jobs=4)
            m.fit(others[tr], t[tr], categorical_feature=cat_idx)
            p = np.full((len(va), k), 1e-6)
            p[:, m.classes_] = m.predict_proba(others[va])
            pred[va] = p / p.sum(1, keepdims=True)
        marg = np.bincount(t, minlength=k) / len(t)
        return log_loss(t, np.tile(marg, (len(t), 1)), labels=range(k)) - log_loss(t, pred, labels=range(k))
    pred = np.zeros(len(t))
    for tr, va in KFold(3, shuffle=True, random_state=seed).split(X):
        m = lgb.LGBMRegressor(n_estimators=200, num_leaves=15, learning_rate=0.05, min_child_samples=50,
                              verbose=-1, n_jobs=4)
        m.fit(others[tr], t[tr], categorical_feature=cat_idx)
        pred[va] = m.predict(others[va])
    return r2_score(t, pred)


def main() -> None:
    df = build_features(pl.read_csv(DATA / "train.csv"))
    X = to_matrix(df)
    y = df[TARGET].to_numpy()
    rng = np.random.default_rng(0)
    pos = np.flatnonzero(y == 1)
    neg = rng.choice(np.flatnonzero(y == 0), len(pos), replace=False)
    # Null band: the same score with the target column permuted (no dependence by construction).
    print(f"{'field':32s} {'pos':>8s} {'neg':>8s} {'pos_null':>8s}", flush=True)
    for j, c in enumerate(RAW_COLS):
        disc = c in CAT_COLS or c in BOOL_COLS or len(np.unique(X[pos, j])) <= 12
        sp = score_field(X[pos], j, disc)
        sn = score_field(X[neg], j, disc)
        Xp = X[pos].copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        s0 = score_field(Xp, j, disc)
        print(f"{c:32s} {sp:+8.4f} {sn:+8.4f} {s0:+8.4f}", flush=True)


if __name__ == "__main__":
    main()
