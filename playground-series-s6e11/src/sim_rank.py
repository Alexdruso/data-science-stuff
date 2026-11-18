"""SIM-6 read: rank sim-world LM students by closeness to the exact Bayes LLR (fold 1, all val rows).

    python src/sim_rank.py sim _clm_sim6_wd_first _clm_sim6_ema_first ...

Per student: corr with the Bayes LLR, AUC, residual variance after a linear fit to Bayes, and the residual
covariance shared with the two reference seeds (arm-B recipe seeds 0/1). The pool can only use a lower *shared*
part; a lower own variance is what averaging seeds already gives.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from data_science_stuff.kaggle.cv import fold_assignment

ROOT = Path(__file__).parent.parent
REFS = {"sim": ("_clm_sim_first_ep10_first", "_clm_sim_first_ep10_s1_first"),
        "sim4": ("_clm_sim4_first_ep10_first", "_clm_sim4_s1_first")}


def main() -> None:
    world, tags = sys.argv[1], sys.argv[2:]
    y = (pl.read_csv(ROOT / "data" / world / "train.csv", columns=["id", "is_fraud"], infer_schema=False)
         .with_columns(pl.col("id").cast(pl.Int64)).sort("id")["is_fraud"].cast(pl.Float64).to_numpy().astype(int))
    va = fold_assignment(y) == 1
    b = np.load(ROOT / "results" / f"{world}_bayes.npy")
    b = b[va] if len(b) == len(y) else b
    yv = y[va]

    def resid(s: np.ndarray) -> np.ndarray:
        c = np.polyfit(b, s, 1)  # error in Bayes-LLR units
        return (s - np.polyval(c, b)) / c[0]

    r0, r1 = (np.load(ROOT / "results" / t / "f1_val.npy") for t in REFS[world])
    e0, e1 = resid(r0), resid(r1)
    print(f"{'student':30s} {'corr':>8s} {'auc':>8s} {'resvar':>7s} {'cov_s0':>7s} {'cov_s1':>7s} {'avg+s1':>8s}")
    rows = [("ref seed0", r0), ("ref seed1", r1), ("ref avg", (r0 + r1) / 2)]
    rows += [(t, np.load(ROOT / "results" / t / "f1_val.npy")) for t in tags if (ROOT / "results" / t / "f1_val.npy").exists()]
    for name, s in rows:
        e = resid(s)
        av = np.corrcoef((s + r1) / 2, b)[0, 1] if name != "ref seed1" else np.nan
        print(f"{name:30s} {np.corrcoef(s, b)[0, 1]:8.5f} {roc_auc_score(yv, s):8.5f} {e.var():7.4f} "
              f"{np.cov(e, e0)[0, 1]:7.4f} {np.cov(e, e1)[0, 1]:7.4f} {av:8.5f}")


if __name__ == "__main__":
    main()
