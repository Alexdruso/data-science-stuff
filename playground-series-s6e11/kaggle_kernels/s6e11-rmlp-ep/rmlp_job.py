"""PR-46: RealMLP_TD member, longer training. One process per GPU: (epochs, seed) per job. 5-fold community split
(StratifiedKFold(5, shuffle=True, random_state=42) on train.csv order); last epoch, no early stopping; test = fold mean."""
import gc, glob, io, os, subprocess, sys, time
from contextlib import redirect_stdout
import numpy as np, pandas as pd

JOBS = [(4, 100), (8, 100)]


def run(epochs: int, seed: int) -> None:
    import torch
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder
    from pytabkit import RealMLP_TD_Classifier
    D = os.environ.get("S6E11_D") or os.path.dirname(glob.glob("/kaggle/input/**/train.csv", recursive=True)[0])
    tr = pd.read_csv(f"{D}/train.csv"); te = pd.read_csv(f"{D}/test.csv")
    y = tr["is_fraud"].astype(float).astype(int).values
    tr = tr.drop(columns=["id", "is_fraud"]); te = te.drop(columns=["id"])
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(tr)), y))
    cat = [c for c in tr.columns if tr[c].dtype == bool or not pd.api.types.is_numeric_dtype(tr[c])]
    num = [c for c in tr.columns if c not in cat]
    dec = [c for c in num if (tr[c] % 1 != 0).any()]

    def coded(a, b):
        codes, uniq = pd.factorize(a)
        look = {u: i for i, u in enumerate(uniq)}
        return codes.astype("int32"), b.map(look).fillna(-1).astype("int32")

    new = []
    RAW = os.environ.get("RAW") == "1"
    for c in ([] if RAW else num):
        tr[c + "_int"], te[c + "_int"] = coded(np.floor(tr[c]), np.floor(te[c])); new.append(c + "_int")
    for c in ([] if RAW else dec):
        tr[c + "_cents"], te[c + "_cents"] = coded((tr[c] * 100).round() % 100, (te[c] * 100).round() % 100)
        new.append(c + "_cents")
    for c, nb in [] if RAW else [("merchant_risk_score", 7), ("hours_since_last_txn", 500), ("hours_since_last_txn", 1000)]:
        kb = KBinsDiscretizer(n_bins=nb, encode="ordinal", strategy="quantile", subsample=None)
        n = f"{c}_q{nb}"
        tr[n] = kb.fit_transform(tr[[c]]).ravel().astype("int32"); te[n] = kb.transform(te[[c]]).ravel().astype("int32")
        new.append(n)
    crosses = []
    for cols in [] if RAW else [("merchant_category", "card_type", "txn_count_last_24h"), ("merchant_category", "customer_age")]:
        n = "x_" + "_".join(cols)
        j = lambda d: d[list(cols)].astype(str).agg("_".join, axis=1)  # noqa: E731
        tr[n], te[n] = coded(j(tr), j(te)); new.append(n); crosses.append(n)
    for n in new:
        tr[n] = tr[n].astype("category"); te[n] = te[n].astype("category")
    cats = cat + new
    te_src = [] if RAW else crosses + ["hours_since_last_txn"]
    te_names = [c + "_te" for c in te_src]
    P = dict(verbosity=0, val_metric_name="1-auc_ovr", n_ens=8, n_epochs=epochs, stop_epoch=epochs, batch_size=288,
             use_early_stopping=False, lr=0.053, wd=0.018, sq_mom=0.988, lr_sched="flat_anneal", wd_sched="cos_log_15",
             first_layer_lr_factor=0.25, embedding_size=5, max_one_hot_cat_size=16, hidden_sizes=[512, 256, 128], act="silu",
             p_drop=0.05, p_drop_sched="pow5", plr_hidden_1=16, plr_hidden_2=8, plr_act_name="gelu", plr_lr_factor=0.1151,
             plr_sigma=0.75, ls_eps=0.01, ls_eps_sched="sqrt_cos", add_front_scale=False,
             bias_init_mode="neg-uniform-dynamic-2",
             tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
             random_state=seed)
    import json
    P.update(json.loads(os.environ.get("OVR", "{}")))
    TAG = os.environ.get("TAG", "")
    oof, test = np.zeros(len(tr)), np.zeros(len(te))
    for f, (a, b) in enumerate(folds):
        t = time.time()
        Xa, Xb, Xt = tr.iloc[a].copy(), tr.iloc[b].copy(), te.copy()
        if te_src:
            enc = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=seed)
            Xa[te_names] = enc.fit_transform(Xa[te_src], y[a])
            Xb[te_names] = enc.transform(Xb[te_src]); Xt[te_names] = enc.transform(Xt[te_src])
        model = RealMLP_TD_Classifier(**P)
        with redirect_stdout(io.StringIO()):
            model.fit(Xa, y[a], Xb, y[b], cat_col_names=cats)  # val set only reported, never used (no early stop)
        oof[b] = model.predict_proba(Xb)[:, 1]; test += model.predict_proba(Xt)[:, 1] / 5
        print(f"ep{epochs} s{seed} fold {f}: AUC {roc_auc_score(y[b], oof[b]):.6f} | {(time.time() - t) / 60:.1f} min", flush=True)
        del model; gc.collect(); torch.cuda.empty_cache()
    print(f"ep{epochs} s{seed}: OOF AUC {roc_auc_score(y, oof):.6f}", flush=True)
    OUT = os.environ.get("OUT", "/kaggle/working")
    np.save(f"{OUT}/rmlp_ep{epochs}{TAG}_s{seed}_oof.npy", oof); OUT = os.environ.get("OUT", "/kaggle/working")
    np.save(f"{OUT}/rmlp_ep{epochs}{TAG}_s{seed}_test.npy", test)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(int(sys.argv[1]), int(sys.argv[2]))
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytabkit==1.8.0"], check=False)
        procs = []
        for g, (e, s) in enumerate(JOBS):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            log = open(f"/kaggle/working/job{g}.log", "w")
            procs.append(subprocess.Popen([sys.executable, __file__, str(e), str(s)], env=env, stdout=log,
                                          stderr=subprocess.STDOUT))
        for p in procs:
            p.wait()
        for g in range(len(JOBS)):
            print(f"===== job {g}: {JOBS[g]}"); print(open(f"/kaggle/working/job{g}.log").read()[-4000:])
