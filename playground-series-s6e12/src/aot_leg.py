"""PR-8 (derived from PR-7's mlm_leg.py): any-order causal field-token transformer, label first.

Sequence = [label, x_pi(1), ..., x_pi(27)] for a random field order pi per row. Input at position i =
value embedding + own-field embedding + next-field embedding (the query: which field comes next), causal
attention; output at i = per-field softmax over field pi(i+1)'s exact values. Readouts over K orders:
  mean : mean_k [log P_k(x|1) - log P_k(x|0)]
  lse  : logsumexp_k log P_k(x|1) - logsumexp_k log P_k(x|0)   (mixture over orders = the Bayes form when each
         row was generated under its own random column order)

    MLM_DUTY=0.5 python src/aot_leg.py --tag a --epochs 14 --k 16 --keep

(The PR-7 docstring follows for the shared loader.)
PR-7: label-conditioned masked field transformer (bidirectional), two readouts.

Every generative member in the pool is autoregressive (GPT-2 / GenTF chains, any-order AR). This leg
fits a bidirectional encoder over exact-value field tokens + the label token with a random-mask
(any-subset) objective, and reads it two ways:

  direct : mask the label only, all 27 fields visible -> log P(y=1|x) - log P(y=0|x)
  pll    : pseudo-likelihood ratio  sum_j [log P(x_j | x_-j, y=1) - log P(x_j | x_-j, y=0)]
           = 27 LLR(x) - sum_j LLR(x_-j)  (a different functional of the generative model than the
           chain-rule LLR the AR members estimate -> errors that may differ in kind)

    python src/mlm_leg.py --folds 1 2 3 4 5 --tag a --d 256 --layers 6 --epochs 12

Runs locally (data/ next to src/) or on Kaggle (finds the csvs under /kaggle/input). Outputs
<out>/_mlm_<tag>_{direct,pll}/f{k}_{val,test}.npy (val in fold order of the id-sorted train rows).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TARGET = "attrition"
KAGGLE = Path("/kaggle/input").exists()
DUTY = float(os.environ.get("MLM_DUTY", "1.0"))


def find(name: str) -> Path:
    if KAGGLE:
        for p in Path("/kaggle/input").rglob(name):
            return p
        raise FileNotFoundError(name)
    return Path(__file__).resolve().parent.parent / "data" / name


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    tr = pd.read_csv(find("train.csv")).sort_values("id").reset_index(drop=True)
    te = pd.read_csv(find("test.csv")).sort_values("id").reset_index(drop=True)
    y = (tr[TARGET] == "Yes").astype(np.int64).to_numpy()
    cols = [c for c in tr.columns if c not in ("id", TARGET)]
    allx = pd.concat([tr[cols], te[cols]], ignore_index=True)  # label-free vocabulary over train+test
    codes = np.zeros((len(allx), len(cols)), dtype=np.int64)
    sizes, off = [], 0
    for j, c in enumerate(cols):
        s = allx[c]
        vc = s.value_counts()
        keep = vc[vc >= 10].index
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            exact = {v: i for i, v in enumerate(sorted(keep))}
            rare = ~s.isin(keep)
            code = s.map(exact).fillna(-1).astype(np.int64).to_numpy()
            nb = 0
            if rare.any():  # rare values -> quantile bins among the rare values
                nb = int(min(64, max(1, rare.sum() // 50)))
                q = pd.qcut(s[rare].rank(method="first"), nb, labels=False)
                code[rare.to_numpy()] = len(exact) + q.to_numpy().astype(np.int64)
            size = len(exact) + nb
        else:
            exact = {v: i for i, v in enumerate(sorted(keep, key=str))}
            code = s.map(exact).fillna(len(exact)).astype(np.int64).to_numpy()
            size = len(exact) + 1
        codes[:, j] = code + off
        sizes.append(size)
        off += size
    print(f"{len(cols)} fields, vocab {off}, sizes {sizes}", flush=True)
    return codes[: len(tr)], codes[len(tr):], y, sizes



class AOT(nn.Module):
    def __init__(self, sizes: list[int], d: int, layers: int, heads: int, drop: float) -> None:
        super().__init__()
        self.nf = len(sizes)
        self.V = sum(sizes)
        self.emb = nn.Embedding(self.V + 2, d)  # + 2 label tokens
        self.fld = nn.Embedding(self.nf + 1, d)  # own field (nf = label)
        self.nxt = nn.Embedding(self.nf, d)  # next field to predict
        self.pos = nn.Parameter(torch.randn(self.nf, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, activation="gelu", batch_first=True,
                                         norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, self.V)
        lo = np.concatenate([[0], np.cumsum(sizes)])
        self.lo = [int(v) for v in lo]
        self.register_buffer("causal", torch.triu(torch.full((self.nf, self.nf), float("-inf")), 1))

    def ll(self, x: torch.Tensor, lab: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
        """x [B, nf] codes, lab [B], perm [B, nf] field order -> per-token log p [B, nf] (float32)."""
        B = x.shape[0]
        xs = x.gather(1, perm)  # fields in generation order
        inp_tok = torch.cat([(self.V + lab)[:, None], xs[:, :-1]], 1)  # [B, nf]
        own = torch.cat([torch.full((B, 1), self.nf, device=x.device, dtype=torch.long), perm[:, :-1]], 1)
        h = self.emb(inp_tok) + self.fld(own) + self.nxt(perm) + self.pos
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            h = self.enc(h, mask=self.causal, is_causal=True)
        h = self.norm(h.float())
        # per-field softmax without materialising [B, nf, V]: group positions by the field they predict
        hf = h.reshape(-1, h.shape[-1])
        pf = perm.reshape(-1)
        tf = xs.reshape(-1)
        out = torch.empty(hf.shape[0], device=x.device, dtype=torch.float32)
        for j in range(self.nf):
            sel = (pf == j).nonzero(as_tuple=True)[0]
            lo, hi = int(self.lo[j]), int(self.lo[j + 1])
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                lg = F.linear(hf[sel], self.head.weight[lo:hi], self.head.bias[lo:hi])
            lg = lg.float()
            out[sel] = lg.gather(1, (tf[sel] - lo)[:, None])[:, 0] - torch.logsumexp(lg, 1)
        return out.view(B, self.nf)


def rand_perm(B: int, nf: int, gen: torch.Generator) -> torch.Tensor:
    return torch.rand(B, nf, generator=gen, device=DEV).argsort(1)


def fit(model: AOT, X: torch.Tensor, Y: torch.Tensor, epochs: int, lr: float, bs: int, seed: int,
        U: torch.Tensor | None = None, bs_u: int = 512, lam_u: float = 1.0, prior: float = 0.178) -> None:
    """U: unlabeled rows (val fold + test) trained by the marginal likelihood
    -log sum_y pi_y P(x|y) (transductive arm); lam_u ramps in linearly over the first epoch."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    n = len(X)
    steps = epochs * (n // bs)
    warm = max(1, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    gen = torch.Generator(device=DEV).manual_seed(seed)
    model.train()
    t0, step, t_last = time.time(), 0, time.time()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen, device=DEV)
        tot, cnt = 0.0, 0
        for s in range(0, n - bs + 1, bs):
            idx = perm[s: s + bs]
            ll = model.ll(X[idx], Y[idx], rand_perm(bs, model.nf, gen))
            loss = -ll.sum(1).mean()
            if U is not None:
                iu = torch.randint(0, len(U), (bs_u,), generator=gen, device=DEV)
                pu = rand_perm(bs_u, model.nf, gen)
                lab = torch.cat([torch.zeros(bs_u, dtype=torch.long, device=DEV),
                                 torch.ones(bs_u, dtype=torch.long, device=DEV)])
                lu = model.ll(U[iu].repeat(2, 1), lab, pu.repeat(2, 1)).sum(1).view(2, bs_u)
                lu = lu + torch.log(torch.tensor([1 - prior, prior], device=DEV))[:, None]
                ramp = min(1.0, (step + 1) / max(1, n // bs))
                loss = loss - lam_u * ramp * torch.logsumexp(lu, 0).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 50 == 0:
                tot += loss.item()
                cnt += 1
            if DUTY < 1.0:
                torch.cuda.synchronize()
                time.sleep((time.time() - t_last) * (1.0 / DUTY - 1.0))
                t_last = time.time()
        print(f"  ep {ep + 1}/{epochs} nll/row {tot / max(cnt, 1):.4f} ({time.time() - t0:.0f}s)", flush=True)
    del opt, scaler


@torch.no_grad()
def score(model: AOT, X: torch.Tensor, k: int, seed: int, bs: int = 4096) -> np.ndarray:
    """[n, k, 2] per-order, per-class log P(x|y) (float32)."""
    model.eval()
    out = np.zeros((len(X), k, 2), dtype=np.float32)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for s in range(0, len(X), bs):
        x = X[s: s + bs]
        n = len(x)
        for kk in range(k):
            t1 = time.time()
            pm = rand_perm(n, model.nf, gen)
            for lab in (0, 1):
                ll = model.ll(x, torch.full((n,), lab, device=DEV, dtype=torch.long), pm).sum(1)
                out[s: s + n, kk, lab] = ll.cpu().numpy()
            if DUTY < 1.0:
                torch.cuda.synchronize()
                time.sleep((time.time() - t1) * (1.0 / DUTY - 1.0))
    return out


def readouts(L: np.ndarray) -> dict[str, np.ndarray]:
    from scipy.special import logsumexp
    return {"mean": (L[:, :, 1] - L[:, :, 0]).mean(1),
            "lse": logsumexp(L[:, :, 1], 1) - logsumexp(L[:, :, 0], 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--tag", default="a")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--k", type=int, default=16, help="orders scored on val AND test (same K on both)")
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--unl", action="store_true", help="transductive: val fold + test rows as unlabeled")
    ap.add_argument("--bs_u", type=int, default=512)
    ap.add_argument("--lam_u", type=float, default=1.0)
    ap.add_argument("--out", default="/kaggle/working" if KAGGLE else "")
    a = ap.parse_args()
    out = Path(a.out) if a.out else Path(__file__).resolve().parent.parent / "results"
    Xtr, Xte, y, sizes = load()
    if os.environ.get("AOT_SIM"):  # ceiling simulation world (src/sim_aot.py): local codes -> global codes
        sd = Path(__file__).resolve().parent.parent / "data" / os.environ["AOT_SIM"]
        Xtr = np.load(sd / "codes.npy").astype(np.int64) + np.concatenate([[0], np.cumsum(sizes)[:-1]])
        y = np.load(sd / "y.npy")
        Xte = Xtr[:8]
    folds = np.zeros(len(y), dtype=np.int64)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y), 1):
        folds[va] = f
    Xtr_t = torch.as_tensor(Xtr, device=DEV)
    Xte_t = torch.as_tensor(Xte, device=DEV)
    Y = torch.as_tensor(y, device=DEV)
    dirs = {r: out / f"_aot_{a.tag}_{r}" for r in ("mean", "lse", "raw")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    for k in a.folds:
        tr = np.where(folds != k)[0]
        va = np.where(folds == k)[0]
        torch.manual_seed(1000 + k + 7919 * int(os.environ.get("AOT_SEED", "0")))
        model = AOT(sizes, a.d, a.layers, a.heads, a.drop).to(DEV)
        t0 = time.time()
        tr_t = torch.as_tensor(tr, device=DEV)
        U = torch.cat([Xtr_t[torch.as_tensor(va, device=DEV)], Xte_t]) if a.unl else None
        if a.bench:
            fit(model, Xtr_t[tr_t[: a.bench * a.bs]], Y[tr_t[: a.bench * a.bs]], 1, a.lr, a.bs, k, U, a.bs_u, a.lam_u)
            print(f"bench {a.bench * a.bs / (time.time() - t0):.0f} rows/s", flush=True)
            t0 = time.time()
            score(model, Xtr_t[torch.as_tensor(va[:20000], device=DEV)], a.k, 0)
            print(f"score {20000 / (time.time() - t0):.0f} rows/s at K={a.k}", flush=True)
            return
        fit(model, Xtr_t[tr_t], Y[tr_t], a.epochs, a.lr, a.bs, 1000 + k + 7919 * int(os.environ.get("AOT_SEED", "0")), U, a.bs_u, a.lam_u)
        if a.keep:
            torch.save(model.state_dict(), dirs["raw"] / f"f{k}_model.pt")
        L = score(model, Xtr_t[torch.as_tensor(va, device=DEV)], a.k, k)
        np.save(dirs["raw"] / f"f{k}_val.npy", L)
        msg = []
        for r, v in readouts(L).items():
            np.save(dirs[r] / f"f{k}_val.npy", v)
            msg.append(f"{r} {roc_auc_score(y[va], v):.5f}")
        kc = [f"K{kk} {roc_auc_score(y[va], readouts(L[:, :kk])['mean']):.5f}" for kk in (1, 4) if kk < a.k]
        print(f"fold {k}: {'  '.join(msg)}  [{' '.join(kc)}] ({time.time() - t0:.0f}s)", flush=True)
        if not a.no_test:
            Lt = score(model, Xte_t, a.k, 100 + k)
            np.save(dirs["raw"] / f"f{k}_test.npy", Lt)
            for r, v in readouts(Lt).items():
                np.save(dirs[r] / f"f{k}_test.npy", v)
        del model, tr_t, U
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
