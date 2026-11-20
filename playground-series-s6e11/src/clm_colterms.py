"""PR-41: per-column LLR terms of a label-first compact LM, OOF for every train row (fold-k rows from f{k}_model.pt).
term_j = log P(seg_j | y=1, prefix) - log P(seg_j | y=0, prefix), mean over K random orders -> [n_train, 24] float32.
    HF_HUB_OFFLINE=1 ~/venvs/lm/bin/python src/clm_colterms.py results/_clm_ema_s1_first --k 4
Output: <mdir>/colterms_oof.npy (train id order).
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
from clm_leg import DATA_DIR, DEV, Table, build_model, field_perm, logits
from features import TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment


@torch.no_grad()
def colterms(model, tb, rows, k, seed, bs=256):
    model.eval()
    nf = tb.NC - 1
    out = torch.zeros(len(rows), nf, device=DEV, dtype=torch.float64)
    rows_t = torch.as_tensor(rows, device=DEV)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for _ in range(k):
        for s in range(0, len(rows), bs):
            idx = rows_t[s : s + bs]
            n = idx.numel()
            perm = field_perm(n, tb.NC, "first", gen)
            x0, tgt, labq = tb.assemble(idx, torch.zeros(n, dtype=torch.long, device=DEV), perm)
            x1 = x0.clone()
            ar = torch.arange(n, device=DEV)
            x1[ar, labq + 1] = tb.LAB + 1
            lp = torch.log_softmax(logits(model, tb, torch.cat([x0, x1])), -1)
            g = tgt.clamp_min(0)[..., None]
            d = (lp[n:].gather(-1, g)[..., 0] - lp[:n].gather(-1, g)[..., 0]).double()
            after = torch.arange(x0.shape[1], device=DEV)[None, :] > labq[:, None] + 1
            d = d * (after & (tgt >= 0))
            # field id of each target position: the column token most recently seen in the input (x0[:, t] is the token before tgt t)
            iscol = (x0 >= tb.COL0) & (x0 < tb.COL0 + nf)
            colid = torch.where(iscol, x0 - tb.COL0, torch.full_like(x0, -1))
            pos = torch.where(iscol, torch.arange(x0.shape[1], device=DEV)[None, :].expand_as(x0), torch.zeros_like(x0))
            last = torch.cummax(pos, 1).values
            fid = colid.gather(1, last)  # -1 before the first column token / label
            fid = torch.where(fid < 0, torch.full_like(fid, nf), fid)
            acc = torch.zeros(n, nf + 1, device=DEV, dtype=torch.float64)
            acc.scatter_add_(1, fid, d)
            out[s : s + n] += acc[:, :nf] / k
            del x0, x1, lp, d
    return out.cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mdir")
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained("gpt2")
    rd = lambda p: pl.read_csv(p, infer_schema=False)  # noqa: E731
    tr = rd(DATA_DIR / "train.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
    te = rd(DATA_DIR / "test.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
    og = rd(DATA_DIR / "orig" / "credit_card_fraud_2026.csv")
    y = build_features(pl.read_csv(DATA_DIR / "train.csv", infer_schema_length=None))[TARGET].to_numpy().astype(int)
    folds = fold_assignment(y)
    cols = [c for c in tr.columns if c not in ("id", TARGET)]
    tb = Table([tr, te, og], cols, tok)
    mdir = Path(a.mdir)
    outp = mdir / "colterms_oof.npy"
    res = np.load(outp) if outp.exists() else np.full((len(y), len(cols)), np.nan, np.float32)
    for k in range(1, 6):
        va = np.where(folds == k)[0]
        if not np.isnan(res[va[0]]).any():
            continue
        model = build_model("distilgpt2", tb)
        model.load_state_dict(torch.load(mdir / f"f{k}_model.pt", map_location=DEV, weights_only=True))
        res[va] = colterms(model, tb, va, a.k, 500 + k)
        np.save(outp, res)
        print(f"fold {k}: sum-of-terms auc {roc_auc_score(y[va], res[va].sum(1)):.5f}", flush=True)
        del model
        torch.cuda.empty_cache()
    print("cols", cols, flush=True)


if __name__ == "__main__":
    main()
