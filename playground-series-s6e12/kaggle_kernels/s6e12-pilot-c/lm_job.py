"""Compact-format GPT-2 leg with the label as a field: label-first, label-last or label-anywhere.

A row is BOS + 25 fields in random order. A field is one learned column token followed by the
GPT-2 tokens of its value; the label is the 25th field (column token LABQ, value LAB0/LAB1).
Targets: the value tokens, END after a value's last token, and the label token after LABQ.
Column tokens are inputs only. The softmax covers the used value tokens + END + 2 labels.
(Compact format after megayak's public S6E11 write-up; label-anywhere after Deotte's S6E10.)

`--label first|last|any` sets where the label field sits during the fit. One fitted model is
read three ways, each a per-row log-odds (mean over K draws of order):
    first  log p(y | BOS)        + sum over all fields of [log p(x | 1) - log p(x | 0)]   (Storyteller)
    last   log p(y | all fields)                                                           (Detective)
    any    log p(y | prefix)     + suffix LLR, label at a uniform random position          (chain)

    ~/venvs/lm/bin/python src/clm_leg.py --folds 1 --label any --epochs 10 --tag _any_ep10 --no_test
Outputs: results/_clm<tag>_{first,last,any}/f{k}_{val,test}.npy (log-odds), f{k}_model.pt in _first.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer




# ---- Kaggle shims for the repo imports --------------------------------------------------
import os, subprocess
from sklearn.model_selection import StratifiedKFold
TARGET = "attrition"
def build_features(df):
    df = df.sort("id")
    if TARGET in df.columns and df[TARGET].dtype == pl.String:
        df = df.with_columns((pl.col(TARGET) == "Yes").cast(pl.Int8).alias(TARGET))
    return df


def fold_assignment(y):
    folds = np.zeros(len(y), dtype=np.int64)
    for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(
            np.zeros(len(y)), y), 1):
        folds[va] = f
    return folds


def _find(name):
    for p in Path("/kaggle/input").rglob(name):
        return p
    raise FileNotFoundError(name)


DATA_DIR = Path("/kaggle/working/data")
(DATA_DIR / "orig").mkdir(parents=True, exist_ok=True)
for _n in ("train.csv", "test.csv"):
    if not (DATA_DIR / _n).exists():
        os.symlink(_find(_n), DATA_DIR / _n)
if not (DATA_DIR / "orig" / "employee_attrition_hr_2026.csv").exists():
    os.symlink(_find("employee_attrition_hr_2026.csv"), DATA_DIR / "orig" / "employee_attrition_hr_2026.csv")
RESULTS_DIR = Path("/kaggle/working")
for _p in Path("/kaggle/input").rglob("_lm_*_orig_e*.pt"):  # replica checkpoints (--ds)
    if not (RESULTS_DIR / _p.name).exists():
        os.symlink(_p, RESULTS_DIR / _p.name)
SUBMISSIONS_DIR = Path("/kaggle/working")
# ------------------------------------------------------------------------------------------
if os.environ.get("S6E12_DATA"):  # ceiling simulation (src/sim_ceiling.py)
    DATA_DIR = DATA_DIR / os.environ["S6E12_DATA"]
DEV = os.environ.get("CLM_DEV", "cuda")
READS = ("first", "last", "any")


class Table:
    """All rows (train, test, orig) as int16 [n, 25, W] token grids on the GPU. Field 24 = label."""

    def __init__(self, frames: list[pl.DataFrame], cols: list[str], tok: AutoTokenizer,
                 value_tokens: bool = False) -> None:
        allv = pl.concat([f.select(cols) for f in frames], how="vertical")
        per, used, pieces = [], set(), {}
        for j, c in enumerate(cols):
            vals = allv[c].to_numpy()
            uniq, inv = np.unique(vals, return_inverse=True)
            bpe = [tok.encode(" " + (str(v).strip() or "None")) for v in uniq]
            if value_tokens:  # one token per (column, value), initialised from its BPE pieces
                ids = [[(j, i)] for i in range(len(uniq))]
                pieces.update({(j, i): b for i, b in enumerate(bpe)})
            else:
                ids = bpe
            used.update(x for xs in ids for x in xs)
            per.append((inv, ids))
        vocab = sorted(used)
        # GPT-2 rows whose mean initialises each output token's embedding
        self.init_rows = [pieces[g] if isinstance(g, tuple) else [g] for g in vocab]
        self.vocab = vocab
        remap = {g: i for i, g in enumerate(vocab)}
        v = len(self.vocab)
        self.V, self.END, self.LAB, self.PAD = v, v, v + 1, v + 3  # outputs: [0, V+3)
        self.COL0 = v + 4
        self.NC = len(cols) + 1
        self.BOS = self.COL0 + self.NC
        self.NTOK = self.BOS + 1
        self.W = 1 + max(len(x) for _, ids in per for x in ids)
        grid = np.full((len(allv), self.NC, self.W), -1, np.int16)
        for j, (inv, ids) in enumerate(per):
            t = np.full((len(ids), self.W), -1, np.int16)
            t[:, 0] = self.COL0 + j
            for i, x in enumerate(ids):
                t[i, 1 : 1 + len(x)] = [remap[g] for g in x]
            grid[:, j, :] = t[inv]
        grid[:, -1, 0] = self.COL0 + len(cols)  # LABQ; the label value is written per batch
        self.grid = torch.from_numpy(grid).to(DEV)
        self.lens = (grid >= 0).sum((1, 2)) + 2  # + BOS + label value
        self.T = int(self.lens.max())
        self.col_names = [tok.encode(" " + c) for c in cols] + [tok.encode(" attrition")]
        self.lab_src = [tok.encode(" False")[0], tok.encode(" True")[0]]
        self.mask = None
        if value_tokens:  # additive output mask per *input* token: an exact field-token likelihood
            m = np.full((self.NTOK, self.V + 3), -1e4, np.float32)
            m[: self.V, self.END] = 0.0  # after a (single-token) value comes END
            owner = np.array([g[0] for g in vocab])
            for j in range(len(cols)):
                m[self.COL0 + j, : self.V][owner == j] = 0.0  # after column j's token: column j's values
            m[self.COL0 + len(cols), self.LAB : self.LAB + 2] = 0.0  # after LABQ: the two labels
            m[self.LAB : self.LAB + 2, self.END] = 0.0
            m[self.BOS] = 0.0
            m[self.PAD] = 0.0
            self.mask = torch.from_numpy(m).to(DEV)
        self.comma = tok.encode(",")[0]

    def assemble(self, idx: torch.Tensor, lab: torch.Tensor, perm: torch.Tensor
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inputs [B, L], targets [B, L] (-100 = not scored), position of LABQ [B]."""
        b = idx.numel()
        seg = self.grid[idx].long()
        seg[:, -1, 1] = self.LAB + lab.clamp_min(0)
        seg[lab < 0, -1, :] = -1  # unlabeled row: no label field at all
        seg = seg.gather(1, perm[:, :, None].expand(-1, -1, self.W)).reshape(b, -1)
        keep = torch.argsort((seg < 0).to(torch.int8), dim=1, stable=True)
        seg = seg.gather(1, keep)
        n = int((seg >= 0).sum(1).max())
        seq = torch.cat([torch.full((b, 1), self.BOS, device=DEV), seg[:, :n]], 1)
        seq = torch.where(seq < 0, torch.full_like(seq, self.PAD), seq)
        cur, nxt = seq[:, :-1], seq[:, 1:]
        is_val = (nxt < self.V) | (nxt == self.LAB) | (nxt == self.LAB + 1)
        tgt = torch.where(is_val, nxt, torch.full_like(nxt, self.END))
        tgt = torch.where((cur == self.PAD) | (cur == self.BOS), torch.full_like(tgt, -100), tgt)
        labq = (cur == self.COL0 + self.NC - 1).float().argmax(1)
        return cur.contiguous(), tgt, labq


def build_model(name: str, tb: Table, dropout: float | None = None) -> torch.nn.Module:
    """Pretrained GPT-2 body with a compact embedding table initialised from the GPT-2 rows."""
    kw = {} if dropout is None else {"resid_pdrop": dropout, "embd_pdrop": dropout, "attn_pdrop": dropout}
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32, **kw)
    w = model.transformer.wte.weight.data
    emb = torch.nn.Embedding(tb.NTOK, w.shape[1])
    with torch.no_grad():
        emb.weight[: tb.V] = torch.stack([w[torch.tensor(r)].mean(0) for r in tb.init_rows])
        emb.weight[tb.END] = w[tb.comma]
        emb.weight[tb.LAB] = w[tb.lab_src[0]]
        emb.weight[tb.LAB + 1] = w[tb.lab_src[1]]
        emb.weight[tb.PAD] = w.mean(0)
        emb.weight[tb.BOS] = w[50256]
        for j, ids in enumerate(tb.col_names):
            emb.weight[tb.COL0 + j] = w[torch.tensor(ids)].mean(0)
    model.transformer.wte = emb
    model.lm_head = torch.nn.Identity()
    return model.to(DEV)


def logits(model: torch.nn.Module, tb: Table, x: torch.Tensor) -> torch.Tensor:
    """fp16 body, fp32 output layer over the V + 3 output tokens."""
    with torch.autocast("cuda", dtype=torch.float16):
        h = model.transformer(input_ids=x).last_hidden_state
    out = h.float() @ model.transformer.wte.weight[: tb.V + 3].T
    return out if tb.mask is None else out + tb.mask[x]


FIXED_ORDER: list[int] | None = None  # --order: one fixed feature order (indices into cols) for fit and scoring
# Fields ranked by single-feature AUC on the ORIGINAL 5k rows (no train labels), strongest first.
ORIG_RANK = ["burnout_score", "engagement_score", "manager_support_score", "work_life_balance_score",
             "overtime_hours_per_week", "salary_hike_pct", "performance_rating", "years_since_promotion", "job_role",
             "perceived_ai_job_risk", "department", "last_review_score", "work_mode", "monthly_income",
             "num_prior_companies", "commute_minutes", "job_level", "years_at_company", "stock_option_level", "age",
             "education_level", "uses_ai_tools_at_work", "training_hours", "gender", "marital_status",
             "business_travel_days_per_year", "total_working_years"]


def field_perm(b: int, nc: int, mode: str, gen: torch.Generator) -> torch.Tensor:
    """Random field order; the label field (index nc-1) first, last, or at a uniform position."""
    if FIXED_ORDER is not None:
        feat = torch.as_tensor(FIXED_ORDER, device=DEV)[None, :].expand(b, -1)
    else:
        feat = torch.rand(b, nc - 1, device=DEV, generator=gen).argsort(1)
    lab = torch.full((b, 1), nc - 1, device=DEV)
    if mode == "first":
        return torch.cat([lab, feat], 1)
    if mode == "last":
        return torch.cat([feat, lab], 1)
    return torch.rand(b, nc, device=DEV, generator=gen).argsort(1)


def length_batches(lens: np.ndarray, rows: np.ndarray, bs: int, rs: np.random.RandomState,
                   group: int = 64) -> np.ndarray:
    """Random batches of similar length (sorted inside chunks of `group` batches)."""
    o = rs.permutation(rows)[: len(rows) // bs * bs]
    for c in range(0, len(o), bs * group):
        s = o[c : c + bs * group]
        o[c : c + bs * group] = s[np.argsort(lens[s], kind="stable")]
    return o.reshape(-1, bs)[rs.permutation(len(o) // bs)]


def fit(model: torch.nn.Module, tb: Table, rows: np.ndarray, y_dev: torch.Tensor, mode: str,
        epochs: int, lr: float, bs: int, seed: int, ckpt: Path | None = None,
        resample: tuple[np.ndarray, np.ndarray, float] | None = None, wd: float = 0.0,
        ema: float = 0.0, pos_w: float = 1.0, mix: float = 0.0) -> None:
    """Fit; with `ckpt` the state is saved after every epoch and a rerun resumes from it.

    `resample=(pos_rows, neg_rows, frac)` draws a fresh `frac` of the negatives every epoch (same step count as a
    fixed subsample of `rows`), so the fit sees all negatives instead of one subsample ten times.
    """
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    params = [p for p in model.parameters()]
    shadow = [p.detach().clone() for p in params] if ema > 0 else None
    scaler = torch.amp.GradScaler()
    per = len(rows) // bs
    total = per * epochs
    start = 0
    if ckpt is not None and ckpt.exists():
        st = torch.load(ckpt, map_location=DEV, weights_only=True)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        start = int(st["epoch"]) + 1
        if shadow is not None and "ema" in st:
            for d, v in zip(shadow, st["ema"]):
                d.copy_(v)
        print(f"  resumed after epoch {start}", flush=True)
    model.train()
    t0, run, step = time.time(), 0.0, start * per
    print(f"  fit {len(rows)} rows, label {mode}, {total} steps", flush=True)
    for ep in range(start, epochs):
        gen = torch.Generator(device=DEV).manual_seed(seed * 1000 + ep)
        rs = np.random.RandomState((seed * 1000 + ep) % 2**31)
        ep_rows = rows
        if resample is not None:
            pos_r, neg_r, frac = resample
            ep_rows = np.concatenate([pos_r, neg_r[rs.random(len(neg_r)) < frac]])
        bt = torch.as_tensor(length_batches(tb.lens, ep_rows, bs, rs), device=DEV)
        for s in range(min(per, len(bt))):
            for grp in opt.param_groups:
                grp["lr"] = lr * min(1.0, (step + 1) / 200) * max(0.0, 1 - step / total)
            idx = bt[s]
            lab_b = y_dev[idx]
            perm_b = field_perm(bs, tb.NC, mode, gen)
            if mix > 0 and bool((lab_b < 0).any()):  # PR-42: exact mixture likelihood for unlabeled rows (label first)
                unl = lab_b < 0
                x, tgt, _ = tb.assemble(idx, lab_b.clamp_min(0), perm_b)
                xu, tu, _ = tb.assemble(idx[unl], torch.ones(int(unl.sum()), dtype=torch.long, device=DEV), perm_b[unl])
                lg = logits(model, tb, x)
                tl = F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100,
                                     reduction="none").view(tgt.shape)
                lgu = logits(model, tb, xu)
                tlu = F.cross_entropy(lgu.view(-1, lgu.shape[-1]), tu.reshape(-1), ignore_index=-100,
                                      reduction="none").view(tu.shape)
                ll0 = -tl[unl].sum(1)
                ll1 = -tlu.sum(1)
                ll0 = ll0 + mix  # test rows come from the true prior: undo the negative subsampling in the y=0 term
                nll_u = -torch.logsumexp(torch.stack([ll0, ll1]), 0)
                ntok = (tgt >= 0).sum()
                loss = (tl[~unl].sum() + nll_u.sum()) / ntok
                del xu, tu, lgu, tlu
            elif pos_w != 1.0:
                x, tgt, _ = tb.assemble(idx, lab_b, perm_b)
                lg = logits(model, tb, x)  # SIM-6: up-weight every token of the positive rows
                tl = F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100,
                                     reduction="none").view(tgt.shape)
                rw = torch.where(y_dev[idx] == 1, pos_w, 1.0)[:, None] * (tgt >= 0)
                loss = (tl * rw).sum() / rw.sum()
            else:
                x, tgt, _ = tb.assemble(idx, lab_b, perm_b)
                lg = logits(model, tb, x)
                loss = F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.reshape(-1), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if shadow is not None:
                with torch.no_grad():
                    torch._foreach_lerp_(shadow, [p.detach() for p in params], 1.0 - ema)
            run += loss.item() if (step + 1) % 50 == 0 else 0.0
            step += 1
            if step % 2000 == 0:
                print(f"  step {step}/{total} loss {run / 40:.4f} "
                      f"{(step - start * per) * bs / (time.time() - t0):.0f} rows/s", flush=True)
                run = 0.0
            del x, tgt, lg, loss
        if ckpt is not None:
            tmp = ckpt.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep,
                        **({"ema": shadow} if shadow is not None else {})}, tmp)
            tmp.replace(ckpt)
    if shadow is not None:  # score with the averaged weights
        with torch.no_grad():
            for p, v in zip(params, shadow):
                p.copy_(v)
        print(f"  EMA weights ({ema}) loaded", flush=True)
    del opt, scaler, shadow


@torch.no_grad()
def score(model: torch.nn.Module, tb: Table, rows: np.ndarray, mode: str, k: int, seed: int,
          bs: int = 256, temp: float = 1.0, topk: int = 0, floor: float = -14.0) -> np.ndarray:
    """Per-row log-odds for one read: log p(y=1|prefix) - log p(y=0|prefix) + suffix LLR; mean over k."""
    model.eval()
    srt = np.argsort(tb.lens[rows], kind="stable")
    rows_t = torch.as_tensor(rows[srt], device=DEV)
    out = torch.zeros(len(rows), device=DEV, dtype=torch.float64)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for _ in range(k):
        for s in range(0, len(rows), bs):
            idx = rows_t[s : s + bs]
            n = idx.numel()
            perm = field_perm(n, tb.NC, mode, gen)
            x0, tgt, labq = tb.assemble(idx, torch.zeros(n, dtype=torch.long, device=DEV), perm)
            ar = torch.arange(n, device=DEV)
            x1 = x0.clone()
            has = labq + 1 < x0.shape[1]  # label value is an input unless it is the very last token
            x1[ar[has], labq[has] + 1] = tb.LAB + 1
            lg_all = logits(model, tb, torch.cat([x0, x1])) / temp
            if topk:  # PR-36: the generator's sampling rule (top-k renormalised; tokens outside get `floor`)
                kth = lg_all[..., : tb.V + 1].topk(topk, -1).values[..., -1:]
                vals = lg_all[..., : tb.V + 1]
                lg_all = torch.cat([vals.masked_fill(vals < kth, -1e4), lg_all[..., tb.V + 1 :]], -1)
            lp = torch.log_softmax(lg_all, -1)
            if topk:
                lp = lp.clamp_min(floor)
            del lg_all
            head = lp[ar, labq, tb.LAB + 1] - lp[ar, labq, tb.LAB]
            after = torch.arange(x0.shape[1], device=DEV)[None, :] > labq[:, None] + 1
            m = (after & (tgt >= 0)).double()  # tokens after the label value
            g = tgt.clamp_min(0)[..., None]
            ll = (lp[n:].gather(-1, g)[..., 0] - lp[:n].gather(-1, g)[..., 0]).double()
            out[s : s + n] += (head.double() + (ll * m).sum(1)) / k
            del x0, x1, tgt, lp, ll, m
    res = np.empty(len(rows))
    res[srt] = out.cpu().numpy()
    del out
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--label", default="any", choices=READS)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--neg_frac", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--k_val", type=int, default=4)
    ap.add_argument("--k_test", type=int, default=2)
    ap.add_argument("--no_test", action="store_true")
    ap.add_argument("--bench", type=int, default=0, help="stop the fit after N steps (speed check)")
    ap.add_argument("--pos_frac", type=float, default=1.0, help="keep this fraction of the positives (learning curve)")
    ap.add_argument("--unlab_val", action="store_true",
                    help="label any only: add ALL of the fold's val rows to the fit without a label field "
                         "(label-free density over the rows that get scored; all of them, so they are alike)")
    ap.add_argument("--unlab_test", type=float, default=0.0, help="same for this fraction of the test rows")
    ap.add_argument("--pad_shuffle", default="", help="PR-26: comma list of fields to add again as row-shuffled copies")
    ap.add_argument("--cols", default="", help="comma list: model only these fields (PR-23: the dependent block R)")
    ap.add_argument("--neg_resample", action="store_true", help="fresh negative subsample every epoch")
    ap.add_argument("--seed", type=int, default=0, help="offset to every seed (init order, batches, negatives)")
    ap.add_argument("--orig_pos_rep", type=int, default=0,
                    help="PR-30: add the 20k original rows (labels from orig), positives repeated this many times")
    ap.add_argument("--orig_only", action="store_true",
                    help="SIM-4: fit on the 20k original rows only (all of them, orig labels) = a generator replica")
    ap.add_argument("--pseudo_test", default="",
                    help="S12-2: npy of teacher log-odds on the test rows (test id order, teacher fit without this fold); "
                         "labels drawn once from them (prevalence-matched), positives + neg_frac of negatives added")
    ap.add_argument("--init_pt", default="", help="SIM-5: start the fit from this state_dict (same table)")
    ap.add_argument("--wd", type=float, default=0.0, help="SIM-6: AdamW weight decay")
    ap.add_argument("--dropout", type=float, default=None, help="SIM-6: resid/embd/attn dropout (GPT-2 default 0.1)")
    ap.add_argument("--ema", type=float, default=0.0, help="SIM-6: score with an EMA of the weights (decay per step)")
    ap.add_argument("--pos_w", type=float, default=1.0, help="SIM-6: loss weight of the positive rows' tokens")
    ap.add_argument("--score_pt", default="", help="PR-36: only score fold val with this saved model (no fit)")
    ap.add_argument("--temp", type=float, default=1.0, help="PR-36: scoring temperature")
    ap.add_argument("--topk", type=int, default=0, help="PR-36: scoring top-k truncation over value tokens + END")
    ap.add_argument("--mix_test", type=float, default=0.0,
                    help="PR-42 (label first): add this fraction of the test rows unlabeled, trained by the exact mixture "
                         "likelihood -log sum_y P(y, x) (the model's own posterior, no pseudo-labels)")
    ap.add_argument("--value_tokens", action="store_true",
                    help="one token per (column, value), embedding = mean of its GPT-2 BPE pieces (field-token LM "
                         "with a pretrained body)")
    ap.add_argument("--order", default="",
                    help="fixed feature order for fit and scoring: csv | rev | orig_desc | orig_asc | comma list")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    reads = READS if a.label == "any" else (a.label,)
    outs = {r: RESULTS_DIR / f"_clm{a.tag}_{r}" for r in reads}
    for o in outs.values():
        o.mkdir(exist_ok=True)
    mdir = outs[reads[0]]

    tok = AutoTokenizer.from_pretrained("gpt2")
    rd = lambda p: pl.read_csv(p, infer_schema=False)  # noqa: E731
    tr = rd(DATA_DIR / "train.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
    te = rd(DATA_DIR / "test.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
    og = rd(DATA_DIR / "orig" / "employee_attrition_hr_2026.csv")
    ref = build_features(pl.read_csv(DATA_DIR / "train.csv", infer_schema_length=None))
    assert (ref["id"].to_numpy() == tr["id"].to_numpy()).all()
    y = ref[TARGET].to_numpy().astype(int)
    folds = fold_assignment(y)
    if a.pad_shuffle:  # fresh independent draws of each field, shuffled within each frame (fixed seeds)
        sh = a.pad_shuffle.split(",")
        tr, te, og = [f.with_columns([pl.col(c).shuffle(seed=7 + i * 31 + j).alias(f"{c}_x") for j, c in enumerate(sh)])
                      for i, f in enumerate((tr, te, og))]
    cols = [c for c in tr.columns if c not in ("id", TARGET)]
    if a.cols:
        keep_cols = a.cols.split(",")
        assert set(keep_cols) <= set(cols), set(keep_cols) - set(cols)
        cols = [c for c in cols if c in keep_cols]
    if a.order:
        global FIXED_ORDER
        named = {"csv": cols, "rev": cols[::-1], "orig_desc": ORIG_RANK, "orig_asc": ORIG_RANK[::-1]}
        seq = named.get(a.order, a.order.split(","))
        assert sorted(seq) == sorted(cols), set(cols) ^ set(seq)
        FIXED_ORDER = [cols.index(c) for c in seq]
        print(f"fixed order {a.order}: {seq[:4]} ...", flush=True)
    t0 = time.time()
    tb = Table([tr, te, og], cols, tok, a.value_tokens)
    ntr, nte = len(tr), len(te)
    print(f"table {tuple(tb.grid.shape)} V {tb.V} T {tb.T} mean len {tb.lens[:ntr].mean():.1f} "
          f"({time.time() - t0:.0f}s)", flush=True)
    y_dev = torch.zeros(len(tb.lens), dtype=torch.long, device=DEV)
    y_dev[:ntr] = torch.as_tensor(y, device=DEV)

    for k in a.folds:
        if all((outs[r] / f"f{k}_val.npy").exists() for r in reads):
            continue
        rng = np.random.default_rng(1000 + k + a.seed)
        tr_idx, va_idx = np.where(folds != k)[0], np.where(folds == k)[0]
        keep = (y[tr_idx] == 1) | (rng.random(len(tr_idx)) < a.neg_frac)
        if a.pos_frac < 1:  # separate stream, so the negative subsample is the same at every pos_frac
            keep &= (y[tr_idx] == 0) | (np.random.default_rng(2000 + k).random(len(tr_idx)) < a.pos_frac)
        fit_idx = tr_idx[keep]
        if a.unlab_val or a.unlab_test > 0:
            assert a.label == "any"
            te_rows = np.arange(ntr, ntr + nte)
            unl = np.concatenate([va_idx if a.unlab_val else va_idx[:0],
                                  te_rows[rng.random(nte) < a.unlab_test]])
            y_dev[:ntr] = torch.as_tensor(y, device=DEV)
            y_dev[torch.as_tensor(unl, device=DEV)] = -1
            fit_idx = np.concatenate([fit_idx, unl])
            print(f"  + {len(unl)} unlabeled rows (val + test)", flush=True)
        if a.mix_test > 0:
            assert a.label == "first"
            te_rows = np.arange(ntr, ntr + nte)
            mt = te_rows[rng.random(nte) < a.mix_test]
            y_dev[torch.as_tensor(mt, device=DEV)] = -1
            fit_idx = np.concatenate([fit_idx, mt])
            print(f"  + {len(mt)} unlabeled test rows (mixture likelihood)", flush=True)
        if a.orig_pos_rep:
            oy = og[TARGET].cast(pl.Int64).to_numpy()
            og_idx = np.arange(ntr + nte, ntr + nte + len(og))
            y_dev[torch.as_tensor(og_idx, device=DEV)] = torch.as_tensor(oy, device=DEV)
            o_keep = og_idx[(oy == 1) | (rng.random(len(og_idx)) < a.neg_frac)]
            fit_idx = np.concatenate([fit_idx, o_keep, *[og_idx[oy == 1]] * (a.orig_pos_rep - 1)])
            print(f"  + {len(fit_idx) - keep.sum()} original rows ({int(oy.sum())} positives x{a.orig_pos_rep})",
                  flush=True)
        if a.pseudo_test:
            from scipy.optimize import brentq
            from scipy.special import expit
            lo = np.load(a.pseudo_test).astype(float)
            assert len(lo) == nte
            sh = brentq(lambda c: expit(lo + c).mean() - y.mean(), -20, 20)  # prevalence match, no val labels
            yt = (np.random.default_rng(3000 + k + a.seed).random(nte) < expit(lo + sh)).astype(int)
            te_rows = np.arange(ntr, ntr + nte)
            y_dev[torch.as_tensor(te_rows, device=DEV)] = torch.as_tensor(yt, device=DEV)
            t_keep = te_rows[(yt == 1) | (rng.random(nte) < a.neg_frac)]
            fit_idx = np.concatenate([fit_idx, t_keep])
            print(f"  + {len(t_keep)} pseudo-labelled test rows ({yt.sum()} positives, shift {sh:+.3f})", flush=True)
        if a.orig_only:
            oy = og[TARGET].cast(pl.Int64).to_numpy()
            fit_idx = np.arange(ntr + nte, ntr + nte + len(og))
            y_dev[torch.as_tensor(fit_idx, device=DEV)] = torch.as_tensor(oy, device=DEV)
            keep = np.zeros(0, bool)
            print(f"  orig-only fit: {len(fit_idx)} rows, {int(oy.sum())} positives", flush=True)
        # the fit sees neg_frac of the negatives: every read's label head is off by log(neg_frac)
        prior_fix = np.log(a.neg_frac / max(a.pos_frac, 1e-9))
        torch.manual_seed(1000 + k + a.seed)
        model = build_model(a.model, tb, a.dropout)
        if a.init_pt:
            model.load_state_dict(torch.load(a.init_pt, map_location=DEV))
            print(f"  init from {a.init_pt}", flush=True)
        print(f"fold {k}:", flush=True)
        if a.score_pt:
            model.load_state_dict(torch.load(a.score_pt, map_location=DEV, weights_only=True))
            sv = score(model, tb, va_idx, "first", a.k_val, k, temp=a.temp, topk=a.topk) + prior_fix
            np.save(outs["first"] / f"f{k}_val.npy", sv)
            print(f"  fold {k} read first: val auc {roc_auc_score(y[va_idx], sv):.5f} (T {a.temp}, top-k {a.topk})", flush=True)
            del model
            torch.cuda.empty_cache()
            continue
        if a.bench:
            t1 = time.time()
            fit(model, tb, fit_idx[: a.bench * a.bs], y_dev, a.label, 1, a.lr, a.bs, 1000 + k)
            torch.cuda.synchronize()
            print(f"  bench {a.bench * a.bs / (time.time() - t1):.0f} rows/s, peak "
                  f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
            t1 = time.time()
            sv = score(model, tb, va_idx[:20000], "first", 1, 0)
            print(f"  score {20000 / (time.time() - t1):.0f} rows/s; auc {roc_auc_score(y[va_idx[:20000]], sv):.4f}",
                  flush=True)
            del model
            torch.cuda.empty_cache()
            return
        rsm = None
        if a.neg_resample:
            assert a.pos_frac == 1 and not (a.unlab_val or a.unlab_test > 0)
            rsm = (tr_idx[y[tr_idx] == 1], tr_idx[y[tr_idx] == 0], a.neg_frac)
        fit(model, tb, fit_idx, y_dev, a.label, a.epochs, a.lr, a.bs, 1000 + k + a.seed, mdir / f"f{k}_ckpt.pt",
            resample=rsm, wd=a.wd, ema=a.ema, pos_w=a.pos_w, mix=-float(np.log(a.neg_frac)) if a.mix_test > 0 else 0.0)
        torch.save(model.state_dict(), mdir / f"f{k}_model.pt")
        (mdir / f"f{k}_ckpt.pt").unlink(missing_ok=True)
        y_dev[:ntr] = torch.as_tensor(y, device=DEV)
        for r in reads:
            t1 = time.time()
            sv = score(model, tb, va_idx, r, a.k_val, k) + prior_fix
            np.save(outs[r] / f"f{k}_val.npy", sv)
            print(f"  fold {k} read {r}: val auc {roc_auc_score(y[va_idx], sv):.5f} ({time.time() - t1:.0f}s)",
                  flush=True)
            if not a.no_test:
                st = score(model, tb, np.arange(ntr, ntr + nte), r, a.k_test, 100 + k) + prior_fix
                np.save(outs[r] / f"f{k}_test.npy", st)
        del model
        torch.cuda.empty_cache()


JOBS = ['--folds 1 --label first --k_val 1 --no_test --neg_frac 0.2 --value_tokens --model distilgpt2 --epochs 8 --order orig_desc --tag _p_vt_desc', '--folds 1 --label first --k_val 1 --no_test --neg_frac 0.2 --value_tokens --model distilgpt2 --epochs 8 --order orig_asc --tag _p_vt_asc']

if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:
        procs = []
        for g, args in enumerate(JOBS):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            log = open(f"/kaggle/working/job{g}.log", "w")
            procs.append(subprocess.Popen([sys.executable, __file__, *args.split()], env=env,
                                          stdout=log, stderr=subprocess.STDOUT))
        for p in procs:
            p.wait()
        for g in range(len(JOBS)):
            print(f"===== job {g}: {JOBS[g]}")
            print(open(f"/kaggle/working/job{g}.log").read()[-6000:])
        if not False:
            for pt in Path("/kaggle/working").rglob("*_model.pt"):
                pt.unlink()
        for d in Path("/kaggle/working/data").rglob("*.csv"):
            d.unlink()
