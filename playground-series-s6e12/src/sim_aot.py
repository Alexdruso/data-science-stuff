"""Ceiling simulation from a saved aot_leg model (s6e11 lesson: measure the gap to an exact Bayes ceiling).

World: y ~ Bernoulli(prior); x ~ AOT(x | y) in the FIXED csv field order (so the Bayes log-odds is exact with
one pass: log P(x|1) - log P(x|0) + prior log-odds). Writes data/sim_aot/{codes.npy, y.npy, bayes.npy}.

    MLM_DUTY=0.5 python src/sim_aot.py --tag u --fold 1 --n 699689
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from aot_leg import AOT, DEV, DUTY, load

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="u")
ap.add_argument("--fold", type=int, default=1)
ap.add_argument("--n", type=int, default=699689)
ap.add_argument("--prior", type=float, default=0.1779)
ap.add_argument("--bs", type=int, default=8192)
a = ap.parse_args()
root = Path(__file__).resolve().parent.parent
_, _, _, sizes = load()
m = AOT(sizes, 256, 6, 8, 0.1).to(DEV)
m.load_state_dict(torch.load(root / "results" / f"_aot_{a.tag}_raw" / f"f{a.fold}_model.pt", map_location=DEV))
m.eval()
nf, lo = m.nf, m.lo
g = torch.Generator(device=DEV).manual_seed(123 + int(os.environ.get("SIM_SEED", "7")))


@torch.no_grad()
def sample(lab: torch.Tensor) -> torch.Tensor:
    B = len(lab)
    perm = torch.arange(nf, device=DEV).repeat(B, 1)
    xs = torch.zeros(B, nf, dtype=torch.long, device=DEV)
    for t in range(nf):
        inp = torch.cat([(m.V + lab)[:, None], xs[:, :-1]], 1)
        own = torch.cat([torch.full((B, 1), nf, device=DEV, dtype=torch.long), perm[:, :-1]], 1)
        h = m.emb(inp) + m.fld(own) + m.nxt(perm) + m.pos
        with torch.autocast("cuda", dtype=torch.float16):
            h = m.enc(h[:, : t + 1], mask=m.causal[: t + 1, : t + 1], is_causal=True)
        h = m.norm(h[:, t].float())
        lg = torch.nn.functional.linear(h, m.head.weight[lo[t]: lo[t + 1]], m.head.bias[lo[t]: lo[t + 1]]).float()
        xs[:, t] = lo[t] + torch.multinomial(torch.softmax(lg, -1), 1, generator=g)[:, 0]
    return xs


@torch.no_grad()
def bayes(x: torch.Tensor) -> np.ndarray:
    B = len(x)
    perm = torch.arange(nf, device=DEV).repeat(B, 1)
    l1 = m.ll(x, torch.ones(B, dtype=torch.long, device=DEV), perm).sum(1)
    l0 = m.ll(x, torch.zeros(B, dtype=torch.long, device=DEV), perm).sum(1)
    return (l1 - l0).cpu().numpy() + np.log(a.prior / (1 - a.prior))


rng = np.random.default_rng(int(os.environ.get("SIM_SEED", "7")))
y = (rng.random(a.n) < a.prior).astype(np.int64)
codes = np.zeros((a.n, nf), np.int32)
bay = np.zeros(a.n, np.float32)
t0 = time.time()
for s in range(0, a.n, a.bs):
    t1 = time.time()
    lab = torch.as_tensor(y[s: s + a.bs], device=DEV)
    x = sample(lab)
    bay[s: s + a.bs] = bayes(x)
    codes[s: s + a.bs] = x.cpu().numpy()
    if DUTY < 1.0:
        torch.cuda.synchronize()
        time.sleep((time.time() - t1) * (1.0 / DUTY - 1.0))
    if (s // a.bs) % 10 == 0:
        print(f"{s + a.bs} rows {time.time() - t0:.0f}s", flush=True)
out = root / "data" / os.environ.get("SIM_OUT", "sim_aot")
out.mkdir(exist_ok=True)
np.save(out / "codes.npy", codes - np.array(lo[:nf], dtype=np.int32))  # per-field local codes
np.save(out / "y.npy", y)
np.save(out / "bayes.npy", bay)
print(f"Bayes AUC {roc_auc_score(y, bay):.5f}  pos rate {y.mean():.4f}", flush=True)
