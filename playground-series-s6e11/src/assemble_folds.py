"""Assemble per-fold clm_leg outputs (results/<tag>/f{k}_{val,test}.npy) into one bank dir for pool pricing.

    python src/assemble_folds.py results/_clm_5f_ema_first ext/own_ema5f/ema5f [--allow_missing_test]

Writes <out>_oof.npy (train id order, val rows filled per fold) and <out>_test.npy (mean of the fold test scores),
the `*_oof.npy / *_test.npy` pair format `stacking.load_oof_banks` reads.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from data_science_stuff.kaggle.cv import fold_assignment

ROOT = Path(__file__).parent.parent


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    y = np.load(ROOT / "results" / "pool_lab.npz")["y"]
    folds = fold_assignment(y)
    oof = np.full(len(y), np.nan)
    tests = []
    for k in range(1, 6):
        oof[folds == k] = np.load(src / f"f{k}_val.npy")
        t = src / f"f{k}_test.npy"
        if t.exists():
            tests.append(np.load(t))
        elif "--allow_missing_test" not in sys.argv:
            raise FileNotFoundError(t)
    assert not np.isnan(oof).any()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{out}_oof.npy", oof)
    np.save(f"{out}_test.npy", np.mean(tests, 0))
    print(f"{out}: OOF AUC {roc_auc_score(y, oof):.5f}, folds "
          + " ".join(f"{roc_auc_score(y[folds == k], oof[folds == k]):.5f}" for k in range(1, 6))
          + f", test from {len(tests)} folds")


if __name__ == "__main__":
    main()
