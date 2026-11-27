"""PR-51: tree members trained on a ranking objective (AUC surrogate) instead of log loss. One query group = all fold-train
rows, so XGBoost's pairwise objective samples positive-negative pairs, i.e. it optimises AUC directly. 5-fold community
split, test = fold mean.   python src/rank_trees.py ARM"""
import os, sys
from pathlib import Path
import numpy as np, polars as pl, xgboost as xgb
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
from features import CAT_COLS, RAW_COLS, TARGET, build_features
from data_science_stuff.kaggle.cv import fold_assignment
ARMS = {"pair_d3": dict(objective="rank:pairwise", max_depth=3, learning_rate=0.05, n=3000),
        "pair_d6": dict(objective="rank:pairwise", max_depth=6, learning_rate=0.03, n=1500)}
arm = sys.argv[1]; A = ARMS[arm]; folds_run = [int(f) for f in os.environ.get("FOLDS", "1,2,3,4,5").split(",")]
D = Path(__file__).parent.parent / "data"
tr = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None))
te = build_features(pl.read_csv(D / "test.csv", infer_schema_length=None))
y = tr[TARGET].to_numpy().astype(int); folds = fold_assignment(y)
X, Xt = tr.select(RAW_COLS).to_pandas(), te.select(RAW_COLS).to_pandas()
for c in CAT_COLS:
    X[c] = X[c].astype("category"); Xt[c] = Xt[c].astype(X[c].dtype)
dte = xgb.DMatrix(Xt, enable_categorical=True)
p = {"objective": A["objective"], "tree_method": "hist", "max_depth": A["max_depth"], "learning_rate": A["learning_rate"],
     "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8, "max_bin": 256, "seed": 0,
     "lambdarank_pair_method": "mean", "lambdarank_num_pair_per_sample": 8, "eval_metric": "auc",
     "nthread": int(os.environ.get("NTHREAD", 4))}
oof, test = np.zeros(len(y)), np.zeros(len(Xt))
for k in folds_run:
    a, b = folds != k, folds == k
    # one 560k-row group runs single-threaded; random contiguous groups of G rows sample the same uniform pos-neg pairs
    ia = np.random.default_rng(k).permutation(np.flatnonzero(a)); G = 2000
    da = xgb.DMatrix(X.iloc[ia], y[ia], enable_categorical=True)
    da.set_group([G] * (len(ia) // G) + ([len(ia) % G] if len(ia) % G else []))
    db = xgb.DMatrix(X[b], y[b], enable_categorical=True)
    bst = xgb.train(p, da, A["n"])
    oof[b] = bst.predict(db); test += bst.predict(dte) / 5
    print(f"{arm} fold {k}: {roc_auc_score(y[b], oof[b]):.5f}", flush=True)
if len(folds_run) == 5:
    print(f"{arm} OOF {roc_auc_score(y, oof):.5f}", flush=True)
    out = Path(__file__).parent.parent / "ext" / f"own_rank_{arm}"; out.mkdir(parents=True, exist_ok=True)
    np.save(out / "oof.npy", oof); np.save(out / "test.npy", test)
