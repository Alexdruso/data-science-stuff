"""Ceiling simulation: sample a synthetic competition from a known LM generator, with exact Bayes log-odds.

The generator is a fitted compact label-first LM (`clm_leg.py`). Rows are sampled label first (y ~ Bernoulli(prior)),
then the 24 fields in a FIXED column order, value tokens from the tempered softmax restricted to value tokens + END.
Because the order is fixed and every token probability is known, the exact Bayes log-odds of each sampled row is
    log(prior / (1 - prior)) + sum_t [log p_T(x_t | 1, x_<t) - log p_T(x_t | 0, x_<t)]
(up to the multiple-tokenisations-per-string approximation that the real GReaT generator shares).

Writes data/sim/train.csv (id, 24 fields as strings, is_fraud), data/sim/test.csv (a small placeholder) and
results/sim_bayes.npy (Bayes log-odds in id order). Students are then trained on data/sim with the usual folds
(`S6E11_DATA=data/sim`), and their fold-k val AUC is compared with the Bayes AUC on the same rows.

    HF_HUB_OFFLINE=1 ~/venvs/lm/bin/python src/sim_ceiling.py --model_pt results/_clm_first_ep10_s1_first/f1_model.pt
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from clm_leg import DEV, Table, build_model
from features import TARGET

from data_science_stuff.kaggle.io import competition_dirs

DATA_DIR, RESULTS_DIR, _ = competition_dirs(__file__)


@torch.no_grad()
def generate(model: torch.nn.Module, tb: Table, y: torch.Tensor, temp: float, gen: torch.Generator
             ) -> tuple[list[list[list[int]]], np.ndarray]:
    """Sample one batch: per row, per field, the list of value-token ids (compact vocab); exact Bayes LLR."""
    b = y.numel()
    nf = tb.NC - 1
    w = model.transformer.wte.weight[: tb.V + 1]  # value tokens + END
    yy = torch.cat([y, 1 - y])  # second half: same tokens, flipped label
    x = torch.stack([torch.full((2 * b,), tb.BOS, device=DEV), torch.full((2 * b,), tb.COL0 + nf, device=DEV),
                     tb.LAB + yy], 1)
    with torch.autocast("cuda", dtype=torch.float16):
        out = model.transformer(input_ids=x, use_cache=True)
    past, h = out.past_key_values, out.last_hidden_state[:, -1]
    field = torch.zeros(b, dtype=torch.long, device=DEV)
    cnt = torch.zeros(b, dtype=torch.long, device=DEV)
    done = torch.zeros(b, dtype=torch.bool, device=DEV)
    need_col = torch.ones(b, dtype=torch.bool, device=DEV)  # next input is a column token
    llr = torch.zeros(b, dtype=torch.float64, device=DEV)
    rows: list[list[list[int]]] = [[[] for _ in range(nf)] for _ in range(b)]
    toks, flds = [], []
    for _ in range(4 * tb.T):
        if bool(done.all()):
            break
        # decide this step's input for every row
        inp = torch.full((b,), tb.PAD, dtype=torch.long, device=DEV)
        sample_rows = ~done & ~need_col
        if bool(sample_rows.any()):
            lg = (h.float() @ w.T) / temp
            after_col = cnt == 0
            lg[:b][after_col, tb.V] = -float("inf")  # a value has at least one token
            lg[b:][after_col, tb.V] = -float("inf")
            force_end = cnt >= tb.W - 1
            lg[:b][force_end, : tb.V] = -float("inf")
            lg[b:][force_end, : tb.V] = -float("inf")
            lp = torch.log_softmax(lg, -1)
            s = torch.multinomial(lp[:b].exp(), 1, generator=gen)[:, 0]
            d = (lp[:b].gather(1, s[:, None]) - lp[b:].gather(1, s[:, None]))[:, 0].double()
            d = torch.where(force_end, torch.zeros_like(d), d)  # a forced END carries no evidence
            sgn = torch.where(y == 1, 1.0, -1.0).double()
            llr += torch.where(sample_rows, sgn * d, torch.zeros_like(d))
            is_end = sample_rows & (s == tb.V)
            is_val = sample_rows & (s < tb.V)
            inp = torch.where(is_val, s, inp)
            toks.append(torch.where(is_val, s, torch.full_like(s, -1)))
            flds.append(field.clone())
            cnt = torch.where(is_val, cnt + 1, cnt)
            field = torch.where(is_end, field + 1, field)
            cnt = torch.where(is_end, torch.zeros_like(cnt), cnt)
            done = done | (field >= nf)
            need_col = need_col | (is_end & ~done)
        col_rows = ~done & need_col & (inp == tb.PAD)
        inp = torch.where(col_rows, tb.COL0 + field.clamp_max(nf - 1), inp)
        need_col = need_col & ~col_rows
        with torch.autocast("cuda", dtype=torch.float16):
            out = model.transformer(input_ids=torch.cat([inp, inp])[:, None], past_key_values=past, use_cache=True)
        past, h = out.past_key_values, out.last_hidden_state[:, -1]
    tk = torch.stack(toks, 1).cpu().numpy()
    fd = torch.stack(flds, 1).cpu().numpy()
    for i in range(b):
        m = tk[i] >= 0
        for t, f in zip(tk[i][m], fd[i][m]):
            rows[i][f].append(int(t))
    del past, h, out
    return rows, llr.cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_pt", required=True)
    ap.add_argument("--n", type=int, default=699960)
    ap.add_argument("--prior", type=float, default=0.0167)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--out", default="sim")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained("gpt2")
    rd = lambda p: pl.read_csv(p, infer_schema=False)  # noqa: E731
    tr, te = rd(DATA_DIR / "train.csv"), rd(DATA_DIR / "test.csv")
    og = rd(DATA_DIR / "orig" / "credit_card_fraud_2026.csv")
    cols = [c for c in tr.columns if c not in ("id", TARGET)]
    tb = Table([tr, te, og], cols, tok)
    model = build_model("distilgpt2", tb)
    model.load_state_dict(torch.load(a.model_pt, map_location=DEV, weights_only=True))
    model.eval()
    rng = np.random.default_rng(0)
    y = (rng.random(a.n) < a.prior).astype(np.int64)
    gen = torch.Generator(device=DEV).manual_seed(0)
    vals: list[list[str]] = []
    llr = np.zeros(a.n)
    t0 = time.time()
    for s in range(0, a.n, a.bs):
        yb = torch.as_tensor(y[s : s + a.bs], device=DEV)
        rows, l = generate(model, tb, yb, a.temp, gen)
        llr[s : s + len(l)] = l
        for r in rows:
            vals.append([tok.decode([int(tb.vocab[t]) for t in f]).strip() for f in r])
        if (s // a.bs) % 50 == 0:
            print(f"  {s + len(l)}/{a.n} rows ({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()
    out = DATA_DIR / a.out
    out.mkdir(exist_ok=True)
    df = pl.DataFrame({c: [v[j] for v in vals] for j, c in enumerate(cols)}).with_columns(
        pl.Series("id", np.arange(a.n)), pl.Series(TARGET, y))
    df.select(["id", *cols, TARGET]).write_csv(out / "train.csv")
    df.head(2000).select(["id", *cols]).with_columns(pl.col("id") + a.n).write_csv(out / "test.csv")
    (out / "orig").mkdir(exist_ok=True)
    og.write_csv(out / "orig" / "credit_card_fraud_2026.csv")
    bayes = np.log(a.prior / (1 - a.prior)) + llr
    np.save(RESULTS_DIR / f"{a.out}_bayes.npy", bayes)
    from sklearn.metrics import roc_auc_score
    print(f"wrote {out}; Bayes AUC (all rows) {roc_auc_score(y, bayes):.5f}; positives {y.sum()}", flush=True)
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
