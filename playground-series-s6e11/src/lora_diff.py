"""PR-37: low-rank class difference. P0 = a fitted label-first compact LM read with the y=0 prefix;
P1 = the same model + a rank-r LoRA adapter fitted on the fold-train positives only (still fed the y=0 prefix),
so the positive conditional is restricted to a low-rank deviation from the negative one.
Score = log P1(x) - log P0(x) over K random field orders (same orders for both).

    HF_HUB_OFFLINE=1 ~/venvs/lm/bin/python src/lora_diff.py --base results/_clm_ema_first/f1_model.pt \
        --fold 1 --rank 4 --epochs 20 --tag r4
Output: results/_lora_<tag>/f{fold}_val.npy (+ per-epoch held-out positive NLL in the log).
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from clm_leg import DATA_DIR, DEV, RESULTS_DIR, Table, build_model, field_perm, length_batches, logits
from features import TARGET, build_features

from data_science_stuff.kaggle.cv import fold_assignment


class LoRA(torch.nn.Module):
    """Wraps a GPT-2 Conv1D (y = x W + b, W [in, out]) with a low-rank update x A B * scale."""

    def __init__(self, base: torch.nn.Module, r: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        n_in, n_out = base.weight.shape
        self.A = torch.nn.Parameter(torch.randn(n_in, r, device=DEV) / math.sqrt(n_in))
        self.B = torch.nn.Parameter(torch.zeros(r, n_out, device=DEV))
        self.scale = alpha / r
        self.on = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if self.on:
            y = y + (x @ self.A.to(x.dtype) @ self.B.to(x.dtype)) * self.scale
        return y


def add_lora(model: torch.nn.Module, r: int, alpha: float, targets: tuple[str, ...]) -> list[LoRA]:
    mods = []
    for blk in model.transformer.h:
        for name in targets:
            parent, attr = (blk.attn, name) if name in ("c_attn", "c_proj") else (blk.mlp, name[4:])
            m = LoRA(getattr(parent, attr), r, alpha)
            setattr(parent, attr, m)
            mods.append(m)
    return mods


def set_lora(mods: list[LoRA], on: bool) -> None:
    for m in mods:
        m.on = on


def batch_nll(model: torch.nn.Module, tb: Table, idx: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Per-row summed NLL of the field tokens after a y=0 label prefix (label first)."""
    n = idx.numel()
    x, tgt, labq = tb.assemble(idx, torch.zeros(n, dtype=torch.long, device=DEV), field_perm(n, tb.NC, "first", gen))
    lp = torch.log_softmax(logits(model, tb, x), -1)
    after = torch.arange(x.shape[1], device=DEV)[None, :] > labq[:, None] + 1
    m = (after & (tgt >= 0)).float()
    tok = lp.gather(-1, tgt.clamp_min(0)[..., None])[..., 0]
    return -(tok * m).sum(1)


@torch.no_grad()
def seq_ll(model: torch.nn.Module, tb: Table, rows: np.ndarray, k: int, seed: int, bs: int = 256) -> np.ndarray:
    model.eval()
    srt = np.argsort(tb.lens[rows], kind="stable")
    rows_t = torch.as_tensor(rows[srt], device=DEV)
    out = torch.zeros(len(rows), device=DEV, dtype=torch.float64)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for _ in range(k):
        for s in range(0, len(rows), bs):
            idx = rows_t[s : s + bs]
            out[s : s + idx.numel()] -= batch_nll(model, tb, idx, gen).double() / k
    res = np.empty(len(rows))
    res[srt] = out.cpu().numpy()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", default="distilgpt2")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--targets", default="c_attn,c_proj,mlp_c_fc,mlp_c_proj")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--k_val", type=int, default=4)
    ap.add_argument("--hold", type=float, default=0.1, help="held-out fraction of fold-train positives (epoch pick)")
    ap.add_argument("--tag", default="r4")
    a = ap.parse_args()
    out = RESULTS_DIR / f"_lora_{a.tag}"
    out.mkdir(exist_ok=True)

    tok = AutoTokenizer.from_pretrained("gpt2")
    rd = lambda p: pl.read_csv(p, infer_schema=False)  # noqa: E731
    tr = rd(DATA_DIR / "train.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
    te = rd(DATA_DIR / "test.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
    og = rd(DATA_DIR / "orig" / "credit_card_fraud_2026.csv")
    ref = build_features(pl.read_csv(DATA_DIR / "train.csv", infer_schema_length=None))
    assert (ref["id"].to_numpy() == tr["id"].to_numpy()).all()
    y = ref[TARGET].to_numpy().astype(int)
    folds = fold_assignment(y)
    cols = [c for c in tr.columns if c not in ("id", TARGET)]
    tb = Table([tr, te, og], cols, tok)
    k = a.fold
    va_idx = np.where(folds == k)[0]
    pos = np.where((folds != k) & (y == 1))[0]
    rs = np.random.RandomState(7 + k)
    pos = rs.permutation(pos)
    nh = int(len(pos) * a.hold)
    hold, fitp = pos[:nh], pos[nh:]

    torch.manual_seed(11 + k)
    model = build_model(a.model, tb)
    model.load_state_dict(torch.load(a.base, map_location=DEV, weights_only=True))
    for p in model.parameters():
        p.requires_grad_(False)
    mods = add_lora(model, a.rank, a.alpha, tuple(a.targets.split(",")))
    params = [p for m in mods for p in (m.A, m.B)]
    print(f"fold {k}: {len(fitp)} fit / {nh} held-out positives, LoRA r{a.rank} on {a.targets} "
          f"({sum(p.numel() for p in params)} params)", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler()
    per = len(fitp) // a.bs
    total = per * a.epochs
    set_lora(mods, False)
    hb = seq_ll(model, tb, hold, 2, 5).mean()
    set_lora(mods, True)
    print(f"  held-out positive LL under P0: {hb:.3f}", flush=True)
    best, best_ep, step, t0 = -1e9, -1, 0, time.time()
    for ep in range(a.epochs):
        model.train()
        gen = torch.Generator(device=DEV).manual_seed(100 + ep)
        bt = torch.as_tensor(length_batches(tb.lens, fitp, a.bs, np.random.RandomState(100 + ep)), device=DEV)
        run = 0.0
        for s in range(len(bt)):
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1.0, (step + 1) / 100) * max(0.0, 1 - step / total)
            loss = batch_nll(model, tb, bt[s], gen).mean() / 30.0
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            run += loss.item()
            step += 1
        hl = seq_ll(model, tb, hold, 2, 5).mean()
        print(f"  ep {ep + 1}: train nll/30 {run / len(bt):.4f}, held-out pos LL {hl:.3f} "
              f"(P0 {hb:.3f}) {time.time() - t0:.0f}s", flush=True)
        if hl > best:
            best, best_ep = hl, ep + 1
            torch.save({n: p.detach().clone() for n, p in enumerate(params)}, out / f"f{k}_lora.pt")
    st = torch.load(out / f"f{k}_lora.pt", map_location=DEV)
    with torch.no_grad():
        for n, p in enumerate(params):
            p.copy_(st[n])
    print(f"  best epoch {best_ep}", flush=True)
    t1 = time.time()
    l1 = seq_ll(model, tb, va_idx, a.k_val, k)
    set_lora(mods, False)
    l0 = seq_ll(model, tb, va_idx, a.k_val, k)
    np.save(out / f"f{k}_val_l1.npy", l1)
    np.save(out / f"f{k}_val_l0.npy", l0)
    sv = l1 - l0
    np.save(out / f"f{k}_val.npy", sv)
    print(f"  fold {k} LoRA-difference LLR: val auc {roc_auc_score(y[va_idx], sv):.5f} ({time.time() - t1:.0f}s)",
          flush=True)
    del model, opt, scaler
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
