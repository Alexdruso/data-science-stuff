"""Rescore a saved aot_leg fold model with more random orders (new seed), append to the saved per-order
scores, and write readouts at the larger K.

    MLM_DUTY=0.5 python src/aot_rescore.py --tag u --fold 1 --extra 48 [--test]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).parent))
from aot_leg import AOT, DEV, load, readouts, score

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--fold", type=int, default=1)
ap.add_argument("--extra", type=int, default=48)
ap.add_argument("--test", action="store_true")
ap.add_argument("--d", type=int, default=256)
ap.add_argument("--layers", type=int, default=6)
a = ap.parse_args()
R = Path(__file__).resolve().parent.parent / "results"
Xtr, Xte, y, sizes = load()
folds = np.zeros(len(y), dtype=np.int64)
for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y), 1):
    folds[va] = f
va = np.where(folds == a.fold)[0]
model = AOT(sizes, a.d, a.layers, 8, 0.1).to(DEV)
model.load_state_dict(torch.load(R / f"_aot_{a.tag}_raw" / f"f{a.fold}_model.pt", map_location=DEV))
K = None
for split, X, seed in [("val", Xtr[va], 5000 + a.fold)] + ([("test", Xte, 6000 + a.fold)] if a.test else []):
    old = np.load(R / f"_aot_{a.tag}_raw" / f"f{a.fold}_{split}.npy")
    new = score(model, torch.as_tensor(X, device=DEV), a.extra, seed)
    L = np.concatenate([old, new], 1)
    K = L.shape[1]
    np.save(R / f"_aot_{a.tag}_raw" / f"f{a.fold}_{split}_K{K}.npy", L)
    for r, v in readouts(L).items():
        d = R / f"_aot_{a.tag}K{K}_{r}"
        d.mkdir(exist_ok=True)
        np.save(d / f"f{a.fold}_{split}.npy", v)
        if split == "val":
            curve = {k: roc_auc_score(y[va], readouts(L[:, :k])[r]) for k in (16, 32, K)}
            print(f"{a.tag} {r}: " + "  ".join(f"K{k} {s:.5f}" for k, s in curve.items()), flush=True)
