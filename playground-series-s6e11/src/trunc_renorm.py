"""PR-45: renormalise the LM fraud branch over the truncated mrs first tokens (0-12)."""
import os, sys
from pathlib import Path
import numpy as np, polars as pl, torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
import clm_leg as C
from transformers import AutoTokenizer
from features import TARGET, build_features
from data_science_stuff.kaggle.cv import fold_assignment

K, FOLD = int(os.environ.get("K", 4)), int(os.environ.get("FOLD", 1))
MPT = os.environ.get("MPT", f"results/_clm_ema_s1_first/f{FOLD}_model.pt")
tok = AutoTokenizer.from_pretrained("gpt2")
rd = lambda p: pl.read_csv(p, infer_schema=False)
D = C.DATA_DIR
tr = rd(D / "train.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
te = rd(D / "test.csv").with_columns(pl.col("id").cast(pl.Int64)).sort("id")
og = rd(D / "orig" / "credit_card_fraud_2026.csv")
y = build_features(pl.read_csv(D / "train.csv", infer_schema_length=None))[TARGET].to_numpy().astype(int)
folds = fold_assignment(y)
cols = [c for c in tr.columns if c not in ("id", TARGET)]
tb = C.Table([tr, te, og], cols, tok)
jm = cols.index("merchant_risk_score")
remap = {g: i for i, g in enumerate(tb.vocab)}
Z = torch.tensor([remap[tok.encode(f" {i}")[0]] for i in range(13) if tok.encode(f" {i}")[0] in remap], device=C.DEV)
print("zero-set tokens", len(Z), flush=True)
model = C.build_model("distilgpt2", tb)
model.load_state_dict(torch.load(MPT, map_location=C.DEV)); model.eval()
rows = np.where(folds == FOLD)[0]
srt = np.argsort(tb.lens[rows], kind="stable"); rows_t = torch.as_tensor(rows[srt], device=C.DEV)
base = torch.zeros(len(rows), device=C.DEV, dtype=torch.float64); corr = torch.zeros_like(base); q1s = torch.zeros_like(base)
gen = torch.Generator(device=C.DEV).manual_seed(FOLD)
with torch.no_grad():
    for _ in range(K):
        for s in range(0, len(rows), 256):
            idx = rows_t[s:s + 256]; n = idx.numel()
            perm = C.field_perm(n, tb.NC, "first", gen)
            x0, tgt, labq = tb.assemble(idx, torch.zeros(n, dtype=torch.long, device=C.DEV), perm)
            ar = torch.arange(n, device=C.DEV); x1 = x0.clone()
            has = labq + 1 < x0.shape[1]; x1[ar[has], labq[has] + 1] = tb.LAB + 1
            lg = C.logits(model, tb, torch.cat([x0, x1])); lp = torch.log_softmax(lg, -1); del lg
            head = lp[ar, labq, tb.LAB + 1] - lp[ar, labq, tb.LAB]
            after = torch.arange(x0.shape[1], device=C.DEV)[None, :] > labq[:, None] + 1
            m = (after & (tgt >= 0)).double(); g = tgt.clamp_min(0)[..., None]
            ll = (lp[n:].gather(-1, g)[..., 0] - lp[:n].gather(-1, g)[..., 0]).double()
            base[s:s + n] += (head.double() + (ll * m).sum(1)) / K
            pos_m = (x0 == tb.COL0 + jm)  # input = mrs column token -> next target = first mrs value token
            q1 = lp[n:][..., Z].exp().sum(-1).double()  # fraud branch mass on tokens 0-12 at every position
            qm = (q1 * pos_m.double()).sum(1)
            corr[s:s + n] += -torch.log1p(-qm.clamp(max=0.999)) / K; q1s[s:s + n] += qm / K
            del x0, x1, tgt, lp, ll, m
out = {k: np.empty(len(rows)) for k in ("base", "corr", "q1")}
for k, t in (("base", base), ("corr", corr), ("q1", q1s)):
    out[k][srt] = t.cpu().numpy()
np.savez(f"results/_pr45_f{FOLD}.npz", **out)
yv = y[rows]
print(f"q1 median {np.median(out['q1']):.5f} p90 {np.quantile(out['q1'], .9):.5f} max {out['q1'].max():.4f}")
print(f"base auc {roc_auc_score(yv, out['base']):.5f}  corrected {roc_auc_score(yv, out['base'] + out['corr']):.5f}")
