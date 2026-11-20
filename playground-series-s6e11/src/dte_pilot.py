"""PR-27 pilot: digit-key / per-value TE shallow trees, with and without the conditional-independence structure.

Features: raw fields + fold-safe target encodings (sklearn TargetEncoder, inner 5-fold, fit on fold-train only) of
every field's exact value string and of the 6 floats' digit keys (ebm_leg.digit_keys + integer / fraction parts).

    A  all features
    B  A without the raw values of the 5 zero-signal fields (their TE / digit columns kept)
    C  B + interaction constraints: features derived from R in one group, each B field's features in a group of its own

    python src/dte_pilot.py --fold 1 --arms A,B,C [--device cpu]
Writes results/_dte_<arm>/f<k>_val.npy (val rows in np.flatnonzero(folds == k) order).
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from ebm_leg import FLOATS, R_BLOCK, digit_keys
from features import CAT_COLS, RAW_COLS, TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment
from data_science_stuff.kaggle.encoding import add_fold_safe_target_encoding

DATA = Path(__file__).parent.parent / "data" / os.environ.get("S6E11_DATA", "")
RES = Path(__file__).parent.parent / "results"
ZERO = ["distance_from_home_km", "card_age_months", "time_of_day_hour", "day_of_week", "device_type"]


def key_frame(path: Path) -> pd.DataFrame:
    """String keys: exact value of every field, digit keys and int/frac parts of the floats."""
    raw = pd.read_csv(path, usecols=["id", *RAW_COLS], dtype=str)
    out = pd.DataFrame({"id": raw["id"].astype(np.int64)})
    for c in RAW_COLS:
        out[f"k_{c}"] = raw[c]
    for c in FLOATS:
        out[f"k_{c}_int"] = raw[c].str.split(".").str[0]
        out[f"k_{c}_frac"] = raw[c].str.split(".").str[1].fillna("")
    dk = digit_keys(path).drop(columns="id")
    dk.columns = [f"k_{c}" for c in dk.columns]
    return pd.concat([out, dk], axis=1)


def source(feat: str) -> str:
    """The raw field a feature is derived from."""
    name = feat.removeprefix("TE_k_").removesuffix("_f")
    return next(c for c in sorted(RAW_COLS, key=len, reverse=True) if name.startswith(c))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--arms", default="A,B,C")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--margin", default="", help="PR-38: comma list of OOF log-odds npy files (train id order); "
                    "their mean, Platt-fit on fold-train rows, is the XGB base_margin (arm M)")
    ap.add_argument("--terms", default="", help="PR-41: npy [n_train, 24] OOF per-column LM LLR terms added as features (+ sum)")
    ap.add_argument("--smooth", type=float, default=20.0, help="TargetEncoder smoothing (11-18 sharpness screen)")
    ap.add_argument("--nozone", action="store_true", help="PR-44: fit TEs and trees on non-zone rows (Z1 u Z3) only")
    a = ap.parse_args()
    df = build_features(pl.read_csv(DATA / "train.csv", infer_schema_length=None))
    y = df[TARGET].to_numpy().astype(np.int64)
    folds = fold_assignment(y)
    X = df.select(["id", *RAW_COLS]).to_pandas()
    for c in CAT_COLS:
        X[c] = X[c].astype("category")
    keys = key_frame(DATA / "train.csv")
    assert (keys["id"].to_numpy() == X["id"].to_numpy()).all()
    kcols = [c for c in keys.columns if c != "id"]
    tr, va = folds != a.fold, folds == a.fold
    if a.nozone:
        from zone_floor import FL
        v, m = X["velocity_score"].to_numpy(), X["merchant_risk_score"].to_numpy()
        cl = ((X["cvv_retry_count"] == 0) & (X["prior_disputes"] == 0) & ~X[FL].astype(bool).any(axis=1)).to_numpy()
        zone = (m < 13.1) | (cl & (v <= 4.1) & (m < 34.8))
        tr = tr & ~zone
        print(f"  nozone: dropped {int((zone & (folds != a.fold)).sum())} fold-train rows", flush=True)
    ktr, kva = add_fold_safe_target_encoding(keys.loc[tr, kcols], y[tr], [keys.loc[va, kcols]], kcols, {1: "f"},
                                             smooth=a.smooth, inner_cv=5, seed=a.seed)
    te_cols = [c for c in ktr.columns if c.startswith("TE_")]
    full_tr = pd.concat([X.loc[tr, RAW_COLS].reset_index(drop=True), ktr[te_cols].reset_index(drop=True)], axis=1)
    full_va = pd.concat([X.loc[va, RAW_COLS].reset_index(drop=True), kva[te_cols].reset_index(drop=True)], axis=1)
    if a.terms:
        tm = np.load(a.terms)
        tdf = pd.DataFrame(tm, columns=[f"LT_{i}" for i in range(tm.shape[1])])
        tdf["LT_sum"] = tm.sum(1)
        full_tr = pd.concat([full_tr, tdf.loc[tr].reset_index(drop=True)], axis=1)
        full_va = pd.concat([full_va, tdf.loc[va].reset_index(drop=True)], axis=1)
    print(f"fold {a.fold}: {len(te_cols)} TE columns", flush=True)
    for arm in a.arms.split(","):
        cols = list(full_tr.columns) if arm == "A" else [c for c in full_tr.columns if c not in ZERO]
        p = {"objective": "binary:logistic", "eval_metric": "auc", "tree_method": "hist", "device": a.device,
             "max_depth": 3, "learning_rate": 0.05, "max_bin": 2048, "subsample": 0.8, "colsample_bytree": 0.8,
             "min_child_weight": 5, "seed": a.seed, "nthread": int(os.environ.get("NTHREAD", 6))}
        if arm == "C":
            groups: dict[str, list[int]] = {}
            for i, c in enumerate(cols):
                s = source(c)
                groups.setdefault("R" if s in R_BLOCK else s, []).append(i)
            p["interaction_constraints"] = str(list(groups.values()))
        dtr = xgb.DMatrix(full_tr[cols], y[tr], enable_categorical=True)
        dva = xgb.DMatrix(full_va[cols], y[va], enable_categorical=True)
        if a.margin:
            from sklearn.linear_model import LogisticRegression
            mg = np.mean([np.load(f) for f in a.margin.split(",")], axis=0)
            lr = LogisticRegression(C=1e6).fit(mg[tr, None], y[tr])
            off = lr.decision_function(mg[:, None])
            dtr.set_base_margin(off[tr])
            dva.set_base_margin(off[va])
            print(f"  margin: {a.margin} val auc {roc_auc_score(y[va], off[va]):.5f}", flush=True)
            arm = arm + "M"
        if a.terms:
            arm = arm + "T"
        if a.nozone:
            arm = arm + "NZ"
        b = xgb.train(p, dtr, 4000, evals=[(dva, "va")], early_stopping_rounds=300, verbose_eval=False)
        pred = b.predict(dva, iteration_range=(0, b.best_iteration + 1), output_margin=bool(a.margin))
        out = RES / f"_dte{os.environ.get('S6E11_DATA', '')}_{arm}{'_s' + str(a.seed) if a.seed else ''}{'_m' + str(a.smooth) if a.smooth != 20.0 else ''}"
        out.mkdir(exist_ok=True)
        np.save(out / f"f{a.fold}_val.npy", pred)
        print(f"fold {a.fold} arm {arm} auc {roc_auc_score(y[va], pred):.5f} iters {b.best_iteration}", flush=True)
        del dtr, dva, b


if __name__ == "__main__":
    main()
