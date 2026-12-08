"""PR-4: class-conditional latent-class mixture leg (mixture of products, fit by EM).

    python src/mix_leg.py --folds 1 --Ks 64 256 1024 --tag _mix      (Kaggle GPU; CPU works for small K)

P(x | y) = sum_k pi_k prod_j theta_kj(x_j), one mixture per class, fitted on the fold's training rows of
that class. Fields are exact-value codes; monthly_income is 256 label-free quantile bins over
train+test. theta is backed off to the field marginal (pseudo-mass --beta). K is chosen per class by
held-out log-likelihood on an inner 10% split of that class's training rows (label-free criterion,
never the scored fold). Score = log P(x|1) - log P(x|0) + prior log-odds, with each class's
log-likelihood averaged over --restarts EM restarts.

Outputs: results/_mix<tag>/f{k}_{val,test}.npy (log-odds), plus f{k}_info.json (chosen K, held-out ll).
Self-contained (no repo imports) so the same file runs as a Kaggle kernel.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

TARGET = "attrition"
HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("MIX_DATA", HERE.parent / "data"))
OUT_DIR = Path(os.environ.get("MIX_OUT", HERE.parent / "results"))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHUNK = 65536


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Exact-value codes for train+test (id-sorted), y, and the per-field vocabulary sizes."""
    tr = pl.read_csv(DATA_DIR / "train.csv").sort("id")
    te = pl.read_csv(DATA_DIR / "test.csv").sort("id")
    y = (tr[TARGET] == "Yes").cast(pl.Int8).to_numpy() if tr[TARGET].dtype == pl.String else tr[TARGET].to_numpy()
    cols = [c for c in te.columns if c != "id"]
    codes, sizes = [], []
    for c in cols:
        v = pl.concat([tr[c].cast(pl.Utf8), te[c].cast(pl.Utf8)]).to_numpy()
        if c == "monthly_income":
            x = pl.concat([tr[c], te[c]]).cast(pl.Float64).to_numpy()
            edges = np.unique(np.quantile(x, np.linspace(0, 1, 257)[1:-1]))
            inv = np.searchsorted(edges, x, side="right")
        else:
            _, inv = np.unique(v, return_inverse=True)
        codes.append(inv.astype(np.int64))
        sizes.append(int(inv.max()) + 1)
    X = np.stack(codes, 1)
    return X[: len(tr)], X[len(tr):], y.astype(np.int64), sizes


class Mixture:
    """Mixture of products over coded fields; log-parameters kept as [V_j, K] tensors."""

    def __init__(self, sizes: list[int], K: int, marg: list[torch.Tensor], beta: float) -> None:
        self.sizes, self.K, self.marg, self.beta = sizes, K, marg, beta
        self.logpi = torch.full((K,), -math.log(K), device=DEV)
        self.logth: list[torch.Tensor] = []

    def init(self, X: torch.Tensor, gen: torch.Generator) -> None:
        """Each component starts at a random row: 30% of its mass on that row's value, 70% on the marginal."""
        rows = X[torch.randint(len(X), (self.K,), generator=gen, device="cpu").to(DEV)]
        self.logth = []
        for j, V in enumerate(self.sizes):
            th = 0.7 * self.marg[j][:, None].expand(V, self.K).clone()
            th[rows[:, j], torch.arange(self.K, device=DEV)] += 0.3
            self.logth.append(th.log())

    def loglik_k(self, Xc: torch.Tensor) -> torch.Tensor:
        L = self.logpi[None, :].expand(len(Xc), self.K).clone()
        for j in range(len(self.sizes)):
            L += self.logth[j][Xc[:, j]]
        return L

    def loglik(self, X: torch.Tensor) -> torch.Tensor:
        return torch.cat([torch.logsumexp(self.loglik_k(X[i:i + CHUNK]), 1) for i in range(0, len(X), CHUNK)])

    def em_step(self, X: torch.Tensor) -> float:
        Nk = torch.zeros(self.K, device=DEV)
        cnt = [torch.zeros(V, self.K, device=DEV) for V in self.sizes]
        tot = 0.0
        for i in range(0, len(X), CHUNK):
            Xc = X[i:i + CHUNK]
            L = self.loglik_k(Xc)
            lse = torch.logsumexp(L, 1, keepdim=True)
            tot += float(lse.sum())
            r = (L - lse).exp()
            Nk += r.sum(0)
            for j in range(len(self.sizes)):
                cnt[j].index_add_(0, Xc[:, j], r)
        self.logpi = ((Nk + 1.0) / (Nk.sum() + self.K)).log()
        for j in range(len(self.sizes)):
            self.logth[j] = ((cnt[j] + self.beta * self.marg[j][:, None]) / (Nk[None, :] + self.beta)).log()
        return tot / len(X)


def fit(X: torch.Tensor, sizes: list[int], K: int, marg: list[torch.Tensor], beta: float, iters: int,
        seed: int, tol: float = 1e-5) -> Mixture:
    gen = torch.Generator().manual_seed(seed)
    m = Mixture(sizes, K, marg, beta)
    m.init(X, gen)
    prev = -1e18
    for _ in range(iters):
        ll = m.em_step(X)
        if ll - prev < tol:
            break
        prev = ll
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--Ks", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--sub", type=int, default=0, help="debug: use this many training rows")
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    Xtr, Xte, y, sizes = load()
    folds = np.zeros(len(y), np.int64)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y), 1):
        folds[va] = f
    allX = torch.tensor(np.concatenate([Xtr, Xte]), device=DEV)
    marg = [torch.bincount(allX[:, j], minlength=V).float().add(0.5).div(len(allX) + 0.5 * V) for j, V in enumerate(sizes)]
    Xte_t = torch.tensor(Xte, device=DEV)
    out = OUT_DIR / f"_mix{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"device {DEV}, fields {len(sizes)}, sizes {sizes}", flush=True)

    for k in a.folds:
        t0 = time.time()
        tri = np.where(folds != k)[0]
        if a.sub:
            tri = np.random.default_rng(k).choice(tri, a.sub, replace=False)
        vai = np.where(folds == k)[0]
        Xva = torch.tensor(Xtr[vai], device=DEV)
        info: dict[str, object] = {}
        ll_va, ll_te = [], []
        for c in (0, 1):
            Xc = Xtr[tri[y[tri] == c]]
            rng = np.random.default_rng(100 + k)
            hold = rng.random(len(Xc)) < 0.1
            Xin, Xho = torch.tensor(Xc[~hold], device=DEV), torch.tensor(Xc[hold], device=DEV)
            sel = {}
            for K in a.Ks:
                m = fit(Xin, sizes, K, marg, a.beta, a.iters, seed=1000 * k + K)
                sel[K] = float(m.loglik(Xho).mean())
                del m
                print(f"  fold {k} class {c} K {K}: held-out ll {sel[K]:.4f} ({time.time() - t0:.0f}s)", flush=True)
            Kb = max(sel, key=sel.get)
            info[f"class{c}"] = {"K": Kb, "heldout_ll": sel}
            Xall = torch.tensor(Xc, device=DEV)
            lv, lt = torch.zeros(len(vai), device=DEV), torch.zeros(len(Xte), device=DEV)
            for r in range(a.restarts):
                m = fit(Xall, sizes, Kb, marg, a.beta, a.iters, seed=7 + 31 * r + 1000 * k + c)
                lv += m.loglik(Xva) / a.restarts
                if not a.no_test:
                    lt += m.loglik(Xte_t) / a.restarts
                del m
            ll_va.append(lv.cpu().numpy())
            ll_te.append(lt.cpu().numpy())
            del Xin, Xho, Xall
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
        prior = math.log(y[tri].mean() / (1 - y[tri].mean()))
        sv = ll_va[1] - ll_va[0] + prior
        auc = roc_auc_score(y[vai], sv)
        info["auc"] = auc
        np.save(out / f"f{k}_val.npy", sv)
        if not a.no_test:
            np.save(out / f"f{k}_test.npy", ll_te[1] - ll_te[0] + prior)
        (out / f"f{k}_info.json").write_text(json.dumps(info))
        print(f"fold {k}: K {info['class0']['K']}/{info['class1']['K']} val auc {auc:.5f} ({time.time() - t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
