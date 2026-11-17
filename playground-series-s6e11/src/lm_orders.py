"""S12-1: per-order LLR of the fold-k compact label-first LM (K separate column orders, kept apart).
Tests whether the across-order spread (row-level LM uncertainty) carries signal the pool lacks.
    HF_HUB_OFFLINE=1 ~/venvs/lm/bin/python src/lm_orders.py --fold 1 --k 8
Writes results/_lmord_f{k}.npy [n_val, K] (val rows in np.flatnonzero(folds == k) order).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from clm_leg import DATA_DIR, DEV, RESULTS_DIR, Table, build_model, score
from features import TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=1)
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--model_dir", default="_clm_first_ep10_first")
ap.add_argument("--test_k", type=int, default=0)
ap.add_argument("--skip_val", action="store_true")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained("gpt2")
rd = lambda p: pl.read_csv(p, infer_schema=False)  # noqa: E731
tr = rd(DATA_DIR / "train.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
te = rd(DATA_DIR / "test.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
og = rd(DATA_DIR / "orig" / "credit_card_fraud_2026.csv")
ref = build_features(pl.read_csv(DATA_DIR / "train.csv", infer_schema_length=None))
y = ref[TARGET].to_numpy().astype(int)
folds = fold_assignment(y)
cols = [c for c in tr.columns if c not in ("id", TARGET)]
tb = Table([tr, te, og], cols, tok)
model = build_model("distilgpt2", tb)
model.load_state_dict(torch.load(RESULTS_DIR / a.model_dir / f"f{a.fold}_model.pt", map_location=DEV))
va = np.flatnonzero(folds == a.fold)
if a.skip_val:
    va = va[:0]
out = np.column_stack([score(model, tb, va, "first", 1, 500 + j) for j in range(a.k)])
if not a.skip_val:
    np.save(RESULTS_DIR / f"_lmord_f{a.fold}.npy", out)
yv = y[va]
if not a.skip_val:
  print("per-order auc", [round(roc_auc_score(yv, out[:, j]), 5) for j in range(a.k)])
  print("mean auc", round(roc_auc_score(yv, out.mean(1)), 5), "sd-only auc", round(roc_auc_score(yv, out.std(1)), 5))
if a.test_k:  # S12-2 teacher: this fold's model on the test rows
    te_rows = np.arange(len(tr), len(tr) + len(te))
    np.save(RESULTS_DIR / f"_lmord_f{a.fold}_test.npy", score(model, tb, te_rows, "first", a.test_k, 900))
    print("test scored", flush=True)
