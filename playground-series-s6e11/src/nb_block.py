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


def exact_shrink(v_tr: np.ndarray, y_tr: np.ndarray, q_tr: np.ndarray, v_out: np.ndarray, q_out: np.ndarray,
                 m: float) -> np.ndarray:
    """Per-exact-value rate shrunk toward the 1-D smooth q: (n1 + m*q) / (n + m), returned as a logit."""
    d = pl.DataFrame({"v": v_tr, "y": y_tr, "q": q_tr}).group_by("v").agg(
        pl.col("y").sum().alias("n1"), pl.len().alias("n"), pl.col("q").mean().alias("qm"))
    o = pl.DataFrame({"v": v_out, "q": q_out}).join(d, on="v", how="left").with_columns(
        pl.col("n1").fill_null(0), pl.col("n").fill_null(0), pl.col("qm").fill_null(pl.col("q")))
    # shrink toward the smooth evaluated at this row; the n1/n counts carry the value-level evidence
    r = (o["n1"].to_numpy() + m * o["q"].to_numpy()) / (o["n"].to_numpy() + m)
    r = np.clip(r, 1e-6, 1 - 1e-6)
    return np.log(r / (1 - r))


def main() -> None:
    m_exact = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    global OUT
    if m_exact > 0:
        OUT = OUT.parent / f"_nbBx{int(m_exact)}"
    tr = build_features(pl.read_csv(DATA / "train.csv"))
    te = build_features(pl.read_csv(DATA / "test.csv"))
    tr_s = pl.read_csv(DATA / "train.csv", infer_schema=False).with_columns(pl.col("id").cast(pl.Int64)).sort("id")
    te_s = pl.read_csv(DATA / "test.csv", infer_schema=False).with_columns(pl.col("id").cast(pl.Int64)).sort("id")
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
            if m_exact > 0:  # value strings as written in the csv; the smooth evaluated out-of-fold on fold-train
                sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
                q_tri = np.zeros(len(tri))
                for h in range(2):  # 2-way cross-fit so the smooth at fold-train rows is honest too
                    msk = (np.arange(len(tri)) % 2) == h
                    mh = lgb.LGBMClassifier(n_estimators=max(m.best_iteration_, 1), num_leaves=8, learning_rate=0.02,
                                            min_child_samples=200, max_bin=1023, verbose=-1, n_jobs=4)
                    mh.fit(x[tri[~msk]], y[tri[~msk]], categorical_feature=[0] if c in CAT_COLS else "auto")
                    q_tri[msk] = mh.predict_proba(x[tri[msk]])[:, 1]
                vs, vts = tr_s[c].to_numpy(), te_s[c].to_numpy()
                tv[:, j] = exact_shrink(vs[tri], y[tri], q_tri, vs[vai], sig(m.predict(x[vai], raw_score=True)),
                                        m_exact) - prior
                tt[:, j] = exact_shrink(vs[tri], y[tri], q_tri, vts, sig(m.predict(xt, raw_score=True)),
                                        m_exact) - prior
            else:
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
