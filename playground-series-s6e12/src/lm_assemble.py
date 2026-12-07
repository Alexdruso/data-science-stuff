"""Assemble a 5-fold LM leg from results/<dir>/f{k}_{val,test}.npy into keyed predictions.

    python src/lm_assemble.py _clm_first_ep8_first lm_bpe_ep8

OOF = each fold's val log-odds placed at its rows (fold_assignment = community folds); test = mean of the
fold models' test log-odds. Saved with save_predictions (keyed by id) + save_cv_result (run registry).
"""
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from cv_results import save_cv_result
from features import TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment
from data_science_stuff.kaggle.io import competition_dirs
from data_science_stuff.kaggle.predictions import save_predictions

DATA_DIR, RESULTS_DIR, _ = competition_dirs(__file__)
src, name = sys.argv[1], sys.argv[2]
tr = build_features(pl.read_csv(DATA_DIR / "train.csv"))
te_ids = build_features(pl.read_csv(DATA_DIR / "test.csv"))["id"].to_numpy()
y, ids = tr[TARGET].to_numpy(), tr["id"].to_numpy()
f = fold_assignment(y)
oof, tests, scores = np.zeros(len(y)), [], []
for k in range(1, 6):
    v = np.load(RESULTS_DIR / src / f"f{k}_val.npy")
    oof[f == k] = v
    scores.append(float(roc_auc_score(y[f == k], v)))
    t = RESULTS_DIR / src / f"f{k}_test.npy"
    if t.exists():
        tests.append(np.load(t))
test = np.mean(tests, 0) if tests else np.zeros(len(te_ids))
auc = float(roc_auc_score(y, oof))
print(f"{name}: folds {[round(s, 5) for s in scores]} OOF {auc:.5f}, {len(tests)} test files")
save_predictions(RESULTS_DIR, name, oof=oof, test=test, train_ids=ids, test_ids=te_ids, folds=f)
save_cv_result(RESULTS_DIR, name, scores, auc, metric_name="auc", params={"src": src})
np.save(RESULTS_DIR / f"{name}_oof.npy", oof)
