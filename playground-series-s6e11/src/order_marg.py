"""PR-40: marginalise column orders per class. For each of K random orders (same order for both classes), store
log P(x | y, order) for y = 0 and y = 1 (label-first compact LM). Reads:
    mean   mean_k [l1_k - l0_k]                      (what clm_leg.score does)
    lse    logsumexp_k l1_k - logsumexp_k l0_k        (log of the order-averaged likelihoods; lesson 14)
    HF_HUB_OFFLINE=1 ~/venvs/lm/bin/python src/order_marg.py results/_clm_ema_first/f1_model.pt --k 16 --tag ema
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from clm_leg import DATA_DIR, DEV, RESULTS_DIR, Table, build_model, field_perm, logits
from features import TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment


@torch.no_grad()
def per_order(model, tb, rows, k, seed, bs=256):
    model.eval()
    srt = np.argsort(tb.lens[rows], kind="stable")
    rows_t = torch.as_tensor(rows[srt], device=DEV)
    out = np.zeros((2, k, len(rows)))
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for j in range(k):
        for s in range(0, len(rows), bs):
            idx = rows_t[s : s + bs]
            n = idx.numel()
            x0, tgt, labq = tb.assemble(idx, torch.zeros(n, dtype=torch.long, device=DEV), field_perm(n, tb.NC, "first", gen))
            x1 = x0.clone()
            ar = torch.arange(n, device=DEV)
            x1[ar, labq + 1] = tb.LAB + 1
            lp = torch.log_softmax(logits(model, tb, torch.cat([x0, x1])), -1)
            after = torch.arange(x0.shape[1], device=DEV)[None, :] > labq[:, None] + 1
            m = (after & (tgt >= 0)).double()
            g = tgt.clamp_min(0)[..., None]
            out[0, j, s : s + n] = ((lp[:n].gather(-1, g)[..., 0]).double() * m).sum(1).cpu().numpy()
            out[1, j, s : s + n] = ((lp[n:].gather(-1, g)[..., 0]).double() * m).sum(1).cpu().numpy()
            del x0, x1, lp, m
    res = np.empty_like(out)
    res[:, :, srt] = out
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_pt")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--tag", default="ema")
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
    model = build_model("distilgpt2", tb)
    model.load_state_dict(torch.load(a.model_pt, map_location=DEV, weights_only=True))
    va = np.where(folds == a.fold)[0]
    ll = per_order(model, tb, va, a.k, 777)
    out = RESULTS_DIR / f"_ordmarg_{a.tag}"
    out.mkdir(exist_ok=True)
    np.save(out / f"f{a.fold}_ll.npy", ll.astype(np.float32))
    yv = y[va]
    for kk in (4, 8, a.k):
        d = ll[1, :kk] - ll[0, :kk]
        mean = d.mean(0)
        lse = logsumexp(ll[1, :kk], 0) - logsumexp(ll[0, :kk], 0)
        print(f"K={kk}: mean {roc_auc_score(yv, mean):.5f}  lse {roc_auc_score(yv, lse):.5f}  corr {np.corrcoef(mean, lse)[0,1]:.4f}", flush=True)
        if kk == a.k:
            for nm, v in (("mean", mean), ("lse", lse)):
                (RESULTS_DIR / f"_ordmarg_{a.tag}_{nm}").mkdir(exist_ok=True)
                np.save(RESULTS_DIR / f"_ordmarg_{a.tag}_{nm}" / f"f{a.fold}_val.npy", v)


if __name__ == "__main__":
    main()
