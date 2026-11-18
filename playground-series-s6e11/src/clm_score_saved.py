"""Score a saved clm_leg fold model (val and/or test) without refitting — recovery after an OOM during scoring.

    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 ~/venvs/lm/bin/python src/clm_score_saved.py \
        results/_clm_ema_s1_first 4 [--k_val 4 --k_test 4 --neg_frac 0.25 --no_val --no_test]

Uses the same orders/seeds as clm_leg.py (val: seed k, test: seed 100 + k) and the same prior fix, label-first read.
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
from clm_leg import DATA_DIR, DEV, Table, build_model, score  # noqa: E402
from features import TARGET, build_features  # noqa: E402

from data_science_stuff.kaggle.cv import fold_assignment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mdir")
    ap.add_argument("fold", type=int)
    ap.add_argument("--k_val", type=int, default=4)
    ap.add_argument("--k_test", type=int, default=4)
    ap.add_argument("--neg_frac", type=float, default=0.25)
    ap.add_argument("--no_val", action="store_true")
    ap.add_argument("--no_test", action="store_true")
    a = ap.parse_args()
    mdir, k = Path(a.mdir), a.fold
    tok = AutoTokenizer.from_pretrained("gpt2")
    rd = lambda p: pl.read_csv(p, infer_schema=False)  # noqa: E731
    tr = rd(DATA_DIR / "train.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
    te = rd(DATA_DIR / "test.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
    og = rd(DATA_DIR / "orig" / "credit_card_fraud_2026.csv")
    y = build_features(pl.read_csv(DATA_DIR / "train.csv", infer_schema_length=None))[TARGET].to_numpy().astype(int)
    cols = [c for c in tr.columns if c not in ("id", TARGET)]
    tb = Table([tr, te, og], cols, tok)
    ntr, nte = len(tr), len(te)
    model = build_model("distilgpt2", tb)
    model.load_state_dict(torch.load(mdir / f"f{k}_model.pt", map_location=DEV, weights_only=True))
    prior_fix = np.log(a.neg_frac)
    va_idx = np.where(fold_assignment(y) == k)[0]
    if not a.no_val:
        sv = score(model, tb, va_idx, "first", a.k_val, k) + prior_fix
        np.save(mdir / f"f{k}_val.npy", sv)
        print(f"fold {k} read first: val auc {roc_auc_score(y[va_idx], sv):.5f}", flush=True)
    if not a.no_test:
        st = score(model, tb, np.arange(ntr, ntr + nte), "first", a.k_test, 100 + k) + prior_fix
        np.save(mdir / f"f{k}_test.npy", st)
        print(f"fold {k} test scored", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
