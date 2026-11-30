# Predicting Credit Card Fraud (playground-series-s6e11)

**Task**: binary classification — predict `is_fraud` (1.67% positive)
**Metric**: ROC AUC (sample submission is a probability)
**Deadline**: 2026-11-30 23:59 UTC — queried from the source, `kaggle competitions list -s s6e11`,
on 2026-11-01.

---

## ⚠️ CRITICAL: Row-order invariant — always load labels and IDs through build_features()

`features.py::build_features()` sorts every dataframe by `["id"]`. Predictions are saved as keyed
parquet (`results/oof_<name>.parquet` with `id`, `fold`, `pred`) via
`data_science_stuff.kaggle.predictions`; `load_predictions(results, name, ids)` aligns by id.
`y` and ids **must** still come from `build_features()`.

## ⚠️ No leakage — fold-aware rules

1. Target encoding is fold-aware, never global.
2. Original-data aggregates (orig target mean per value) use only the 20k original rows — no
   train targets — so they are leak-free.
3. Note: `cv.fold_assignment` returns folds **1..5**, not 0..4.

---

## Dataset

| Split | Rows | Columns |
|---|---|---|
| train | 699,960 | id + 24 features + `is_fraud` |
| test | 299,984 | id + 24 features |
| original | 20,000 | `data/orig/credit_card_fraud_2026.csv` (Kaggle `uditjain13/credit-card-fraud-detection-2026`), fraud rate 1.70% |

13 numeric (`amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`,
`card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`,
`time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes`), 5 categoricals
(`merchant_category` 12, `card_type` 5, `auth_method` 5, `channel` 5, `device_type` 8), 6 booleans.
No nulls anywhere.

## EDA findings (Day 1, 2026-11-01)

- The original dataset is the generator source: ~97-100% of train values for amount /
  velocity / merchant_risk occur in it; train ranges are clipped inside orig ranges.
- **Signal is close to additive/logistic**: plain LR on one-hot + standardized numerics gives
  OOF 0.9418 (splines 0.9434) vs XGB 0.9468. On the original data alone, LR CV = 0.943.
  Shallow trees beat deep ones (XGB d3 0.94758 > d4 0.94726 > d6 0.94675).
- Strongest drivers (orig LR, standardized): merchant_risk_score, velocity_score,
  cvv_retry_count, is_new_merchant, ip_country_mismatch, auth_method=No Authentication,
  billing_shipping_mismatch, used_vpn, is_ai_generated_scam_attempt.
- No hidden-ID numerics: per-column target encoding never beats the raw monotone AUC.
- Appending the original rows to training folds: flat (+0.00001, XGB d6).

## Current best (2026-11-03 17:30)

- **stack_v5** = LR-on-logits(ebm_i30_s7, ebm_i30_mib256, ebm_i30_s7_mib256, ebm_i30, ebm_i60,
  xgbt2_b2048, xgbt2_b2048_s1, lgbm_d2_b2048, **lm_distilgpt2_ep10**), OOF **0.95085** —
  submitted. LM ep10 solo 0.94987, stack weight .65. Earlier: stack_v4 (ep5 LM) 0.95024,
  stack_v3 (2-ep LM) 0.94920.

**Best public: stack_ext1** (public goodpjw digit-TE OOF bank + our LM ep10, `src/ext_stack.py`),
OOF 0.95194, **LB 0.95212** (top 0.95229 on 11-03). See "11-03 evening" below.

**Next (in flight at hand-off 11-03 ~21:00):**
- Local GPU queue: `lm_distilgpt2_ep10_lr5` fold-1 pilot (`logs/lm_ep10_lr5_f1.log`) →
  column-order rescore K=1..16 of the ep10 f1 model (`logs/lm_rescore_ep10_f1.log`) →
  GReaT-format LM pilot (`--great_format`: full names, "name is value,", label "is_fraud is y,";
  bs 32, `logs/lm_great_ep5_f1.log`). Read each with `src/lm_fold_eval.py` **and** in the
  ext stack (folds-subset snippet logged 11-03), since gains inside our own stack did not
  transfer (ep20: +0.0002 in ours, 0 in ext).
- Kaggle `s6e11-lm-ep20b` (ep20 folds 4-5) finishes ~23:00; low priority now (ep20 adds 0 in the
  ext stack). Kaggle weekly GPU quota is nearly used (~25 h of 30).
- Levers: more LM *kinds* (format, tokenisation, label-first variants) priced inside the ext
  stack; re-pull public OOF banks every day (new members appear); our own digit-TE trees are
  redundant with the bank unless we add something new to them.

## Previous best (2026-11-01 21:25)

- **stack_v2** = LR-on-logits(ebm_i30, ebm_i60, xgbt2_b2048 ×4 seeds, lgbm_d2_b2048), OOF
  **0.94843** — submitted. stack_v1 (no i60/lgbm) 0.94842 also submitted. Best single: ebm_i60
  0.94827 / ebm_i30 0.94824. Submissions so far: xgb_s42, xgbt2_s42, stack_v1, stack_v2.
- Running at hand-off: `ebm_i30_s7` (seed-7 EBM, procs logs/q17.log folds 1-3, q18.log folds
  4-5; the last process assembles `oof_ebm_i30_s7.parquet`; re-run
  `python src/ebm_leg.py --inter 30 --seed 7` to assemble if needed). Add it to the stack.

## Experiments log

| Date | Run | OOF AUC | Notes |
|---|---|---|---|
| 11-01 | xgb_s42 (d6) | 0.94675 | baseline, submitted |
| 11-01 | xgb_orig_s42 | 0.94676 | + orig rows: flat |
| 11-01 | xgb_d4 | 0.94726 | |
| 11-01 | xgb_d3 | 0.94758 | shallower is better |
| 11-01 | xgb_d2 (lr .05, col .8) | **0.94763** | best single so far |
| 11-01 | xgb_d1 | 0.94710 | pure additive is short: pairwise interactions matter |
| 11-01 | xgb_d3_fe (value counts in train+test & orig, amt/bal) | killed | fold1 −0.00035, fold2 −0.00066 vs d3 |
| 11-01 | lrspl_k10 (quantile splines + one-hot) | 0.94361 | stack weight ≈0 over XGB legs |
| 11-01 | stack LR(xgb d2,d3,d4,d6) | 0.94770 | |
| 11-01 | cat d6 lr .06 | fold1 0.94432 | deep trees again weaker |

- "Value absent from orig" flags carry little signal (amount: 2.4% vs 1.65% fraud on 2.6% of
  rows); no exact orig rows in train.
| 11-01 | tune_xgb (40 TPE trials, folds 1-2) | 0.94799 (f1-2) | best d2, gamma .73, max_bin 512, colsample ~1, lambda .03 → `results/best_params_xgb.json` |
| 11-01 | xgbt2_s42 (tuned d2) | **0.94788** | submitted |
| 11-01 | xgbt3_s42 (best d3 trial) | 0.94774 | |
| 11-01 | cat d6 | killed after 3 folds | ~−0.0015 vs XGB per fold; CPU better spent on EBM |
| 11-01 | realmlp 48 ep bs1024 | f1 0.93640, f2 0.93583 | weak NN (256-ep default would take 2.5 h) |
| 11-01 | **ebm_i30** (interpret EBM, 30 pairs, 4 bags) | f1 **0.94688** | best single on fold 1 (xgbt2 f1 0.94624); ~30 min/fold at 2 jobs |
| 11-01 | stack LR(xgbt2,d2,d3,d4,lrspl) | 0.94787 | |

- **GA2M structure**: d2 > d1 and EBM (additive + pairwise) > every tree model → the label
  generator is additive + a few pairwise interactions. Lever direction: better shape functions
  (EBM more bags / interactions, smoothing), not deeper trees.
| 11-01 | xgbt2 seeds 1,2 (max_bin 512) | 0.94790 / 0.94782 | |
| 11-01 | **xgbt2_b2048** (tuned d2, max_bin 2048) | **0.94807** | +0.0002 over 512, all 5 folds up; 8192 identical (0.94807) → saturated |
| 11-01 | xgbt2_b2048 s1 / s2 | 0.94812 / 0.94805 | |
| 11-01 | realmlp_s42 (48 ep) | 0.93243 | weak; stack weight ≈ −0.06 |
| 11-01 | ebm_i30 folds 1,2,4 | 0.94688 / 0.94955 / 0.94782 | vs b2048 0.94652 / 0.94991 / 0.94804 → level, different kind |
| 11-01 | stack LR(b2048×3, xgbt2, d3, lrspl, realmlp) | 0.94810 | before EBM |

- **Fine binning matters**: max_bin 256→512→2048 kept improving XGB d2 (tuner picked 512 from
  {64..512}); the shape functions have sharp local structure (possibly values copied from orig).
| 11-01 | xgbt2_b2048 s3 / lr 0.01 | 0.94810 / 0.94804 | lr 0.01 no gain |
| 11-01 | per-value residual TE (fold-honest, every numeric) on xgbt2_b2048 | +0.00000 | no exact-value memorisation signal; fine-bin gain is threshold precision |
| 11-01 | **ebm_i30** (5 folds) | **0.94824** | best single; folds .94688/.94955/.95278/.94782/.94430 |
| 11-01 | **stack_v1** LR(ebm_i30, b2048×4) | **0.94842** | EBM weight .67; submitted. Adding lr01/lrspl/realmlp: same 0.94842 |
| 11-01 | lgbm_d2_b2048 / xgbt3_b2048 | 0.94802 / 0.94787 | stack with them: 0.94842 (flat) → tree legs are absorbed |

**Lever direction (end of Day 1):** EBM carries the stack (weight ~.67); every extra tree leg is
absorbed. Next: EBM variants (more interactions `ebm_i60` running, more outer bags, other seeds,
`smoothing_rounds`, `max_interaction_bins`), and EBM on more cores. A GReaT label-first GPT-2
leg (root lesson 14) is the untested different-kind lever — needs cloud GPU.
| 11-01 | ebm_i60 | 0.94827 | folds vs i30: −.00011/+.00009/+.00003/+.00002/+.00014 |
| 11-01 | xgbt2_b2048_orig (+20k orig rows) | 0.94793 | −0.00014 vs 0.94807 → orig rows hurt at d2 |
| 11-01 | xgbt2_b2048_oh (max_cat_to_onehot 16) | 0.94798 | −0.00009 → keep partition splits |
| 11-01 | xgbt2_b2048_spw5 (scale_pos_weight 5) | 0.94790 | −0.00017 |
| 11-01 | ebm_i30_s7 (seed 7) | f1 0.94706, f4 0.94793 | (i30 .94688/.94782); folds 2,3,5 finish after 22:00 → assemble + restack next session |
| 11-01 | **stack_v2** (+ebm_i60, lgbm) | **0.94843** | EBM weights .34/.33; submitted. Stacker C 0.01-100 insensitive |

**Next session:** (1) assemble/stack `ebm_i30_s7`; (2) EBM knobs not yet tried — outer_bags 8+,
`max_interaction_bins`, `smoothing_rounds`, `learning_rate`; give it all cores, one heavy job at
a time; (3) day-1 GReaT fingerprint check (root lesson 14) and plan a cloud-GPU label-first
GPT-2 leg — 29 days remain.

## Day 2 (2026-11-02)

| Date | Run | OOF AUC | Notes |
|---|---|---|---|
| 11-02 | ebm_i30_s7 assembled | **0.94837** | best single; stack (3 EBMs + 4 b2048 + lgbm) 0.94847 (+0.00004 ≈ noise) |
| 11-02 | ebm_i30_mib256 | 0.94832 | +0.00008 vs i30, every fold ≥ i30 |
| 11-02 | ebm_i30_mib128_sm150 | 0.94827 | flat; stack of 5 EBMs + 5 trees 0.94848 → EBM side saturated |
| 11-02 | ebm_i30_mb4096 | f1 0.94659 | killed — finer main bins don't help EBM |
| 11-02 | **lm_distilgpt2 pilot** (label-first GPT-2 Storyteller, `src/lm_leg.py`, 2 ep, 25% negs) | sub 0.94331 | fold-1 30k-row subset: EBM 0.94334, base3 stack 0.94343 → **+LM 0.94479 (+0.0014)**; corr(LM, EBM) 0.936 → different kind. `src/lm_sub_eval.py` |
| 11-02 | **lm_distilgpt2** fold 1 (full 140k val, K=3) | f1 0.94536 | below EBM f1 .947 solo, but fold-1 LR stack of 6 legs 0.94711 → **+LM 0.94780 (+0.0007)**, LM weight .39 (largest) |
| 11-02 | **lm_distilgpt2** (5 folds) | 0.94657 | folds .94536/.94776/.95173/.94678/.94167; corr with EBM 0.925 |
| 11-02 | ebm_i30_s7_mib256 (8 bags) | **0.94846** | best single EBM |
| 11-02 | **stack_v3** LR(5 EBMs, 3 trees, lm_distilgpt2) | **0.94920** | same legs without LM 0.94851 → **+0.00069**; LM weight .39; submitted |
| 11-02 | lm_distilgpt2_orig10 (replica: 10 ep on 20k orig rows, then 2 ep/fold) | f1 0.94550 | fold-1 stack gain +0.00074 vs +0.00071 plain → orig pre-fit ≈ noise; both LMs together +0.00076 (a 2nd LM run adds little). `src/lm_fold_eval.py` |
| 11-02 | **lm_distilgpt2_ep5** (5 epochs instead of 2) | f1 **0.94733** | solo ≈ best EBM on fold 1 (.94706); fold-1 stack gain **+0.00159** (2 ep: +0.00071) → **training length is the lever**; loss 1.1395 still falling. Full 5-fold run started 17:50 (~80 min/fold, ends ~23:45) |
| 11-02 | lm_distilgpt2_ep5 fold 2 | f2 0.94963 | ≈ EBM f2 (.94955); fold-2 stack gain **+0.00117** (2 ep: +0.00060) → replicated |
| 11-02 | lm_distilgpt2_ep5 fold 3 | f3 **0.95421** | **beats EBM f3 (.95278) solo** — LM is now the best single leg; fold-3 stack gain **+0.00192** (2 ep +0.00076) |
| 11-02 | lm_distilgpt2_ep5 fold 4 | f4 **0.95000** | beats EBM f4 (.94808) by .0019; fold-4 stack gain **+0.00258** (2 ep +0.00076) |

- **LM leg mechanics** (`src/lm_leg.py`, overlay venv `~/venvs/lm` = main venv + transformers):
  rows as `" short-name value,"` segments (CSV text formatting kept, names shortened to halve
  tokens), label first (`fraud 1,`), column order shuffled per step; softmax restricted to the
  ~used tokens (full 50k-vocab logits OOM on 6 GB). distilgpt2 fp16 trains ~245 rows/s
  (~10 min/epoch at 147k rows), scores ~800 seq/s. Score = logsumexp over K orders of
  log P(x|1) − log P(x|0) + prior. Full run: 2 ep, K=3 val+test, ~70 min/fold.

- **GReaT fingerprint (partial, 11-01):** train values copy orig's text formatting exactly
  (e.g. amount: 92% 2-decimal / 8% 1-decimal, i.e. trailing zero dropped, in train *and*
  orig; velocity/merchant_risk 1 decimal everywhere; one 2-decimal merchant_risk in 700k).
  Consistent with a text LM generator. The GPT-2 tokenizer / label-first checks are still
  TODO (`transformers` is not in the venv).

## Day 3 (2026-11-03)

- The 11-02 23:08 shutdown hit fold 4 during test scoring: `f4_val.npy` existed but no model /
  test preds, and the resume logic would have skipped the fold. Fixed (`lm_leg.py` now saves the
  model *before* scoring); fold 4 is retrained (orphan val kept as `f4_val_orphan.npy`).
- `lm_leg.py --label_last` adds the Detective (label-last, P(y|x) read at `" fraud"`, mean
  logit over K orders). `src/kaggle_lm_build.py` packages `lm_leg.py` as a private Kaggle
  T4×2 kernel running one job per GPU (outputs → `results/_<name>/`, assemble locally).

| Date | Run | OOF AUC | Notes |
|---|---|---|---|
| 11-03 | meta-learner over stack_v3 legs (`src/meta_eval.py`) | LR 0.94921 / LGBM d2 0.94873 / LGBM d2 + raw 0.94875 | GBDT meta loses 0.0005; raw features add nothing → keep LR |
| 11-03 | lm_distilgpt2_ep5 fold 4 retrained | f4 0.94915 | lost run gave .95000 (GPU nondeterminism); fold gains f1-f4 +.00159/.00117/.00192/.00202; adding the 2-ep LM on top: +.00003 avg → drop it |
| 11-03 | **lm_distilgpt2_ep10** fold 1 (Kaggle T4) | f1 **0.94794** | fold-1 stack gain **+0.00199** (ep5 +0.00159, ep2 +0.00071) → still climbing; full run on Kaggle (folds 2-5, `s6e11-lm-ep10`), fold 1 locally |
| 11-03 | lm_distilgpt2_last_ep5 (Detective, label-last) fold 1 | f1 0.94317 | stack gain **+0.00001** → absorbed; dead |
| 11-03 | **lm_distilgpt2_ep5** (5 folds) | **0.94904** | best single leg; f5 .94513 (stack gain +.00192) |
| 11-03 | **stack_v4** (stack_v3 legs, LM 2ep → ep5) | **0.95024** | +0.00104 over v3; submitted |
| 11-03 | lm_distilgpt2_ep10 fold 1 (local) | f1 **0.94846** | stack gain **+0.00230** (Kaggle pilot run of the same config +0.00199: seed noise ~.0003); averaging the two runs (corr .9925) +0.00225 → not variance, capacity/length is the lever |
| 11-03 | stack C 0.01-10, or 3 legs (best EBM + xgb + LM) | 0.95024-0.95025 | stack is just EBM + LM; only a better LM moves it |
| 11-03 | lm_gpt2_ep5 (124M) fold 1 (Kaggle) | f1 0.94756 | stack gain +0.00166 ≈ distilgpt2 ep5 (+0.00159) at 2× cost → capacity is not the lever |
| 11-03 | lm_distilgpt2_ep20 fold 1 (Kaggle) | f1 0.94745 | solo below ep10 but stack gain **+0.00254** (ep10 +0.00230); ep10 + ep20 + gpt2 together +0.00269 → full ep20 run (Kaggle `s6e11-lm-ep20a` folds 2-3, later folds 4-5; fold 1 local) |
| 11-03 | lm_distilgpt2_ep5_lr5 (lr 5e-4) fold 1 | f1 0.94793 | stack gain +0.00199 (lr 2e-4: +.00159; ep10: +.00199/+.00230) → higher lr substitutes ~half the epochs |
| 11-03 | **lm_distilgpt2_ep10** (5 folds; f2-5 Kaggle T4, f1 local) | **0.94987** | folds .94846/.94953/.95518/.95013/.94611 — every fold > ep5. CPU assembly: `src/lm_assemble.py` |
| 11-03 | **stack_v5** (stack_v4 legs, LM ep5 → ep10) | **0.95085** | +0.00061 over v4; + ep5 as an extra leg: 0.95085 (flat); submitted |
| 11-03 | nonlinear stack terms (LM², EBM², LM×EBM, LM hinge splines) | 0.95081-0.95085 | flat vs linear 0.95085 |
| 11-03 | lm_distilgpt2_ep20 fold 1 (local) | f1 0.94750 | stack gain +0.00237 (ep10 +0.00230); ep10 + ep20 together +0.00254 (corr .978) → ~+0.0002 expected from adding ep20 |

### 11-03 evening — we were behind the public notebooks (LB 0.95110 vs top 0.95229)

- **Missed lever: digit fingerprint.** Public notebooks target-encode *digit keys* of the six
  float columns (int part, frac, int/10, int(10x), leading 1-2 digits + length, GPT-2 tokens:
  "96-key digit-trie TE", nested inner-fold TE, smoothing 20/100) → a single XGB d2 / LGBM
  4-leaf reaches **0.9505-0.9515 OOF** (our best tree 0.94807, EBM 0.94846). Fraud rate depends on
  the first decimal (.0/.4 high, .2/.3/.6 low) in every float column. Sources:
  `lazyyeou/s6e11-digit-trie-te-joint-glm-nested-stack`, `goodpjw2008/s6e11-part-6-glm-boost-stack-lb-0-95215`.
- **Public OOF banks share our folds** (StratifiedKFold(5, True, 42), train.csv is id-sorted):
  `goodpjw2008/s6e11-fraud-series-artifacts` → `ext/goodpjw/` (26 members, best gb_bag5 0.95151),
  `nilanjansaha123/96-key-digit-trie-gpt-2-full-refit-hybrid` output → `ext/96-key-…/preds/`.
  `src/ext_stack.py` = LR on logit-ranks over ext + our legs.

| Date | Run | OOF AUC | Notes |
|---|---|---|---|
| 11-03 | ext bank alone (goodpjw) | 0.95159 | |
| 11-03 | **stack_ext1** = goodpjw bank + our ebm×2, xgbt2_b2048, lm_distilgpt2_ep10 | **0.95194** | LM weight .50 (largest) → LM is the different-kind leg; **LB 0.95212** (v5 0.95110); submitted |
| 11-03 | + 96-key bank (5 members) | 0.95192 | flat — same kind |
| 11-03 | lm_distilgpt2_ep20 folds 2, 3 (Kaggle) | .94832 / .95334 | solo below ep10 (.94953/.95518) |
| 11-03 | ext stack, folds 1-3 only, members rank-logit within subset | base .95314 | ext bank alone −0.00028; ext + LM ep10 alone = base (our EBM/tree legs add 0 over the bank); **+ ep20: −0.00002, ep10→ep20 −0.00007** → ep20 does not help in the ext stack; LM length saturated at ep10 there |

## Day 4 (2026-11-04)

- LB top 0.95240 (09:00). New public: masayakawamata GPT-2 label-first OOF bank (GReaT recipe,
  gpt2 small, 10 orders, CV **0.95003**; dataset `masayakawamata/s6e11-gpt2-target-first-oof` →
  `ext/dl/`), goodpjw Part 7 (residual MLPs from the GLM `gbn_bag5_w*`, + masa GPT-2, nested CV
  0.95206, LB 0.95222). Downloads land in `ext/dl/` (alexchilton, malyshevdanil banks slow).
- `src/pool_stack.py` = general bank loader (+ masa `oof.npy/test.npy`, `oof_*.npy` formats),
  dedup by rank corr, LR stack with nested outer CV, `--ablate`.

| Date | Run | OOF AUC | Notes |
|---|---|---|---|
| 11-04 | lm_distilgpt2_ep20 (5 folds, f4/f5 Kaggle ep20b) | 0.94862 | below ep10 |
| 11-04 | pool: goodpjw artifacts + 96-key + our ep10/ebm | 0.951911 | ≈ stack_ext1 |
| 11-04 | **pool_v1** = above + masa GPT-2 + our ep10/ep20/ebm×2/xgb | **0.952033** | without ours 0.951985 → **our LMs add only +0.00005 once masa's LM is in**; masa alone adds +0.00035. C 0.01-10 flat |
| 11-04 | masa vs ep10 per fold | masa .94888/.95032/.95531/.94987/.94585 vs ep10 .94846/.94953/.95518/.95013/.94611 | rank corr .98; avg of the two +0.0005 solo but +0.00005 in the stack → same-kind LMs are absorbed |
| 11-04 | residual LightGBM (4 leaves) on pool_v1 logit, raw + digit features | 0.952017 | null: the pool already has what shallow trees see |
| 11-04 | GReaT-format pilot | killed | masa's LM already *is* GReaT format → same kind, absorbed |
| 11-04 | per-column LM LLRs (ep10 f1, K=4; `src/lm_colscore.py`, `lm_leg.py --colscore`) | f1 gain −0.0003 | 24 col-LLR features on top of a single pooled-stack logit lose; LM total adds −0.00002 → dead |
| 11-04 | orig-row copy check (best orig match over 6 high-card cols) | — | max 3/6 matches, mostly 1 → the generator does not copy orig rows; dead |
| 11-04 | **pool_v2** = all banks (goodpjw, 96-key, masa, alexchilton 38, malyshev own 11) + ours | **0.952188** | alexchilton +0.00014, malyshev +0.00003, ours +0.00008; **submitted** |
| 11-04 | residual LightGBM on pool_v2 with raw + LM logits | 0.952085 | nonlinear meta loses 0.0001 → keep LR |
| 11-04 | fold-1 LM gains over pool_noLM logit (`src/lm_pool_eval.py`) | ep5 −.00004, ep10 +.00000, ep20 +.00001, lr5 −.00007 | the pool has absorbed the LM kind; only a much stronger LM can move it |

**PR (pre-registered 11-04 ~10:40, before the number):** `lm_distilgpt2_allneg` = all negatives
(neg_frac 1.0) + positives ×4, 2.5 epochs (same steps as ep10), fold 1, K=3. Adopt (full 5-fold
leg: Kaggle f2/f3 + local f1/f4/f5) only if f1 solo ≥ 0.94896 (ep10 0.94846 + 0.0005) **and** its
fold-1 gain over pool_noLM beats ep10's (+0.000004). Honest expectation: solo +0.0002-0.0005,
gain within noise → likely fail.
| 11-04 | K=16 vs K=3 column orders (ep10 f1, 40k rows) inside pool_noLM | gain −0.00003/−0.00002 | solo +0.0001 but null in the pool → more orders is dead |
| 11-04 | adversarial validation train vs test (raw, 200k each) | AUC 0.5004 | no shift → OOF ordering trustworthy |
| 11-04 | pool + kernel outputs (sameershaikh glm-boost bag, megayak per-value TE, yekenot RealMLP ×2 csv→`ext/ko_conv`) | 0.952251 (C .1) | |
| 11-04 | pool sweep: C .01/.03 | 0.952289/.952287 | stronger reg helps the bigger pool; pruning (dedup .999/.998, min_auc .948/.949) **loses** (.95222/.95221/.95220/.95205) → weak members carry signal |
| 11-04 | **pool_v3** = 105 members (min_auc .93, dedup .9999, all our legs, C .01) | **0.952304** | ours +0.00010; **submitted**. C .003 0.952221 |

**PR (11-04 ~11:00, before the number): TabPFN-3 leg** (`src/run_tabpfn.py`, v3 checkpoint, ctx = all
fold positives + 90k negatives, raw + digit keys, n_est 2). Bar: fold-1 gain over pool_v3-without-it
≥ +0.00005 (fold-level single-logit read) → then full 5 folds. Prior ~15% (s6e10: our local
TabPFN-3 null; only full-context public 3.5 earned weight).
| 11-04 | raw standardized logits as stacker input (`--raw`) | 0.952230 | rank-logit 0.952304 → keep rank-logit |
| 11-04 | **pool_v4** = 142 members: + ko2 kernel outputs (sameershaikh 10-fold glm-boost bag, seed set, digit-key trees, realmlp-glm; dhananjayk part 3; lazyyeou; georgymamarin) via `ext/ko2`, `ext/ko2_conv` (csv→npy); public blends/stacks dropped (`--drop blend pooled fusion _blend avg5`) | **0.952484** | ours +0.0001 (LMs ep20/ep10/ep5 = coefficients 2-4); **submitted** |

Pool recipe (reproduce): `src/pool_stack.py --ext ext/dl/s6e11-fraud-series-artifacts
ext/96-key-digit-trie-gpt-2-full-refit-hybrid ext/dl/s6e11-gpt2-target-first-oof ext/dl/s6e11-oof-predictions
ext/dl/malyshev_split ext/ko ext/ko_conv ext/goodpjw ext/ko2 ext/ko2_conv --ours <all our legs> --min_auc 0.93
--dedup 0.9999 --C 0.01 --drop blend pooled fusion _blend avg5`. Keep harvesting kernel outputs — every
batch so far has added +0.00005-0.0002.
| 11-04 | **PR all-negatives LM** (`--neg_frac 1 --pos_rep 4 --epochs 2.5`, f1) | f1 **0.94833** | ep10 0.94846 → **FAIL** vs bar 0.94896; pool gain −0.00004. More distinct negatives at equal compute does not help |
| 11-04 | pool + ko3 batch (16 more kernels; npy members in `ext/ko3`, parquet/csv → `ext/ko3_conv`) | 0.952509 | without the 22 ko3_conv members 0.952523 → the 169-member LR starts to overfit; pool gains now ~noise (≤0.00004); ours +0.00005 |
| 11-04 | C .005/.02 on the 169-member pool | .952509/.952511 | flat |
| 11-04 | **instrument calibration**: paired bootstrap (100×, rows) of pool deltas | sd **0.00004** | v4−v3 +0.00018 (4.6 sd), v3−v2 +0.00012, v4−stack_ext1 +0.00054 (sd .0001) → pool deltas ≤0.00004 are noise |
| 11-04 | **PR TabPFN-3** (v3 ckpt, ctx all pos + 90k neg, raw + digit keys, n_est 2) fold 1 | f1 solo **0.94311** | rho(masa) .67 but pool_v4 fold-1 gain −0.000001 → **FAIL** (bar +0.00005); 20 min/fold val. Dead, as in s6e10 |

**PR (11-04 12:25, before the number): semi-supervised Storyteller** (`lm_leg.py --semi
_lm_distilgpt2_ep10`): fold-k fit set += test rows included w.p. q = p + 0.25(1−p), label
re-sampled every epoch ~ Bernoulli(p/q), p = the ep10 **fold-k** model's test posterior (honest
teacher: never saw fold k). Rationale: P(x|fraud) is positive-starved (9.3k rows/fold); test holds
~5k unlabeled frauds (generative EM). f1 pilot, 8 epochs (28k steps vs ep10's 23k). Bar: f1 solo
≥ 0.94896 (ep10 + 0.0005) → full leg. Prior ~20%.
| 11-04 | pool_v5 = pool_v4 sources + ko3 npy members (no ko3_conv) | 0.952523 | +0.00004 vs v4 = 1 sd (noise) → not submitted |
| 11-04 | two-level family stack (per-family LR C .01 → LR over 5 family logits) | 0.95233 | flat LR 0.952523 wins. Family stacks: tree .95186, nn .95139, lm .95077 (5 LMs; masa alone .95003), glm .95073, ebm .95039 |
| 11-04 | scratch-init distilgpt2 LM (no pretraining), ep10, lr 5e-4 / 1e-3, f1 (Kaggle `s6e11-lm-scratch`) | f1 0.94632 / 0.94582 | rho(masa) .970/.974 (more decorrelated) but pool_v4 fold-1 gain −0.00004/+0.00001 = noise → dead. Pretraining helps solo by +0.002 |

**PR (11-04 13:50, before the number): TabPFN-3.5 on Kaggle T4×2** (user accepted the licence;
`kaggle_kernels/s6e11-tabpfn35`, raw features, ctx 150k majority-downsample = all positives,
n_est 2). Fold-1 pilot. Bar: pool_v4 fold-1 gain ≥ +0.00005 → folds 2-5. Prior ~25% (s6e10:
public full-context 3.5 was the top coefficient; our local v3 here was null).
| 11-04 | **PR TabPFN-3.5** (Kaggle T4×2, ctx 150k majority-downsample, raw, n_est 2) fold 1 | f1 solo **0.94717** | 8 min val + 7 min test per fold. pool_v4 fold-1 gain (logit input) **−0.00005 → FAIL**; TabPFN-3 re-read with logits −0.000015 (fail stands; earlier read fed probabilities — `lm_pool_eval.py` now logit-transforms probability members). Not run on folds 2-5 |
| 11-04 | **PR semi-supervised Storyteller** (`--semi _lm_distilgpt2_ep10`, +79.7k test rows, ~5.5k soft positives, ep8) f1 | f1 **0.94796** | ep10 0.94846 → **FAIL** (bar 0.94896); pool_v4 fold-1 gain −0.00002. Unlabeled test rows do not help the generative LM |
| 11-04 | ko4 harvest (areebbb pool 0.95231 = submissions only; alexchilton update; denpugovkin logreg → `ext/ko4_conv`) | 0.952523 | alexchilton update adds no new member after dedup |

### 11-04 hand-off
- **Best OOF: pool_v5 0.952523** (not submitted, +1 sd over v4); **submitted: pool_v2/v3/v4** (v4 0.952484).
- In flight: `lm_distilgpt2_great_ep10` full leg (GReaT format, bs 32, ~4 h/fold incl. scoring,
  resumable: re-run the same command, `logs/lm_great_ep10.log`):
  `HF_HUB_OFFLINE=1 ~/venvs/lm/bin/python src/lm_leg.py --model distilgpt2 --epochs 10 --great_format --bs 32 --k_val 3 --k_test 2 --tag _great_ep10`.
  Price it only in the full pool (fold-level single-logit reads cannot resolve LM variants: sd ≈ gain).
- Dead today (all pre-registered): per-column LLR, K orders, all-negatives, semi-supervised EM,
  scratch-init, TabPFN-3 / 3.5, residual boosting, family stack, raw-logit stacker, orig-copy.
- The lever that keeps paying is **harvesting public same-fold banks** (+0.0001-0.0002 per batch);
  re-list kernels by date every few hours (`ext/ko*/`, convert csv/parquet to `ext/ko*_conv`).

### 11-04 afternoon — own lever: model the generator (replica), not the samples
- Digit fingerprint is **generator-made**: in orig, per-first-decimal fraud rates are noise; in train
  ".0" is fraud-elevated in every float column (amount 1.90% vs orig 1.40%, distance 1.94/1.34,
  hours 2.20/1.84) and digit frequencies are distorted (hours ".9" 48k vs ".5" 83k) = tempered
  token sampling. → a replica of the generator scored like the sampler should reproduce it.
- Prototype memorisation probe (`src/proto_match.py`): max exact matches to the 339 orig fraud rows
  ≤ 16/24 (mostly 11-12) → no row copying; "closer to orig non-fraud" diff AUC 0.82 but pool
  +0.000036 (1 sd) → not a lever.
- `src/replica.py`: distilgpt2, GReaT text, label-first, trained on the 20k ORIGINAL rows only (no
  train labels → leak-free on train, no CV), scored on a 30k fold-1 subset (`src/replica_eval.py`):

| epochs (lr 5e-5, bs 32) | T=1 AUC | T=0.7 AUC | T=0.7 top-k 50 | mean loglik T=1 |
|---|---|---|---|---|
| 10 | 0.87087 | 0.86929 | 0.67225 | −128.457 |
| 20 | 0.91764 | 0.91761 | 0.79862 | −127.991 |
| 40 | 0.92779 | 0.92729 | 0.82488 | −127.126 (T=0.7: −125.910) |

Pool (pool_v4) gain on the 30k subset: e40 −0.00005 (T=1) / −0.00002 (T=0.7). Flattening
(+0.047, then +0.010 for 2× epochs). Train rows are consistently more likely under T=0.7 than T=1
→ data really were sampled tempered. Running e80 (resume from e40) to close it on data, not extrapolation.
| **80** | 0.91962 | 0.91922 | 0.78465 | **−126.163** (T=0.7 −124.804) |

**e80 overfits orig (solo ↓) but its pool_v4 gain jumps to +0.0006** on the 30k subset: +0.00041…
+0.00063 over 5 inner-CV seeds (e40: −0.00027…+0.00011); bootstrap mean +0.00058, sd 0.00038,
P(≤0) 7%. Coefficient **negative** (−0.20 vs pool 1.12) → a suppressor: removes a component the pool
over-trusts. Hypothesis: the generator memorised orig; only a replica that memorises too sees it.
No train labels used → no leakage, no CV.

**PR (11-04 19:35, before the number):** full fold-1 read (140k rows, `src/replica_score.py`, K=2,
T=1, fold-1 rows scored first). Bar: pool_v4 single-logit fold-1 gain ≥ +0.0002 → score all
train+test and add to the pool (full-pool delta must then be ≥ +0.0001 = 2.5 sd). Next if it passes:
longer replicas (e120/e160) — the gain rose with memorisation.
| 11-04 | **PR replica e80, full fold 1** (140k rows, K=2, T=1) | solo 0.93021 | pool_v4 gain **-0.00005**, coef -0.002 -> **FAIL**. The 30k-subset +0.0006 was noise (bootstrap P(<=0)=7%, landed in the tail). Full scoring stopped. An orig-only replica does not add to the pool at e10-e80 |
| 11-04 | pool calibration vs joint generator-artifact counts (#".0" decimals, #short numbers across 6 floats) | ratio y/pool 0.99-1.02 on all groups >18k rows | pool already calibrated along the artifact axis; dead |
| 11-04 | **pool_v5 submitted** (0.952523) | | |

**Day-4 verdict:** every different-kind leg built today (LM per-column, semi-supervised EM, scratch init, TabPFN-3/3.5, orig-only generator replica e10-e80, prototype matching, artifact counts) is absorbed or null on full-fold reads; only bank pooling moved OOF (0.95194 → 0.95252). Untested own avenues: replica e160+ with lr 2e-4 (memorisation regime the generator likely sat in), replica *initialising* our short-format train LM, GReaT-format full leg (stopped after 1h, resumable).
| 11-04 | replica e120 (from e80, +40 ep at lr 2e-4), full fold 1 | solo 0.82020 | loglik -123.7 (still improving) but pool_v4 gain **-0.00003** -> FAIL. Deeper memorisation hurts solo and adds nothing; orig-only generator replica closed at e10-e120, lr 5e-5 to 2e-4 |

## Day 5 (2026-11-05)

- 08:58 PC had rebooted overnight (GReaT ep10 leg died at step 6.5k of fold 1; resumable). LB top 0.95263
  (Hawksartelier); top public notebooks are now rank means of public *files* (goodpjw Part 10 0.95239 =
  0.5 Part 9 + 0.5 amanatar Sovereign file, no CV). goodpjw's honest nested CV is 0.95199; ours 0.95267.
- Harvest: kernels → `ext/ko5/` (new OOF: mikhailnaumov XGB2_12, kava1 xgb_v5, georgymamarin v-new);
  datasets → `ext/ds5/`, csv/npz → `ext/ds5_conv/` via `src/conv_ds5.py` (sadamtorres TabPFN-3.5 +
  GBDT pairs, queyrusi digit CNN, wguesdon trees, malyshev cross-fitted, digit-token joint) +
  goodpjw series-artifacts new version (test-bag members).

| Date | Run | OOF AUC | Notes |
|---|---|---|---|
| 11-05 | pool_v6 = v5 sources + ko5 | 0.952532 | ≈ v5 (noise) |
| 11-05 | **pool_v7** = v6 + ds5 series-artifacts + ds5_conv (170 members after dedup) | **0.952670** | +0.00014 over v6 (3.5 sd); without sadam_* 0.952571 (+0.0001 from their v6 gb/glm pairs), without digitcnn 0.952644, without sadam TabPFN-3.5 0.952670 (0); ours +0.000056; **submitted** |
| 11-05 | exact / leave-one-column-out duplicate rows across train+test | 0 groups | the generator never repeats a row; dead |
| 11-05 | LM per-class logliks (l1, l0 separately; + log P(x); + order spread) vs LLR on top of pool_v7, ep10 f1 40k K=16 | −0.00009 / −0.00012 / −0.00002 | LLR is the right summary; dead |

**PR-1 (11-05 09:36, before the number): Deotte's full Storyteller recipe — replica-initialised GReaT LM.**
Arm: distilgpt2 initialised from our orig-only GReaT replica `great_e40.pt` (40 ep on the 20k original
rows), then label-first GReaT-format fine-tune on fold-1 train, lr 5e-5, 8 epochs, bs 32, 25% negatives,
K=3 val orders (`lm_leg.py --great_format --orig_epochs 40 --lr 5e-5 --epochs 8 --tag _great_r40_ep8`).
Paired control on the other Kaggle T4: identical without the init (`--tag _great_lr5_ep8`).
Instrument: fold-1 solo AUC + `lm_pool_eval.py`-style fold-1 gain over pool_v7's logit.
**Bar:** replica-init f1 solo ≥ 0.9494 (masa's public GReaT LM f1 0.94888 + 0.0005) **and** fold-1 gain over
pool_v7 ≥ +0.0001 → full 5-fold leg. Init effect = init − control (paired). Prior ~15%: our Day-2
short-format orig pre-fit (10 ep, then 2 ep/fold at lr 2e-4) was noise, but that was neither GReaT format nor a
low fine-tune lr, which are the parts of the recipe that would preserve the replica.
PR-1 arm 3 (added 09:45, before any number, same bar): local RTX 2060, replica-e40 init at our tuned lr 2e-4,
10 epochs (`--great_format --orig_epochs 40 --epochs 10 --bs 32 --tag _great_r40_ep10`), fold 1.
| 11-05 | pool_v8 = v7 + goodpjw full 70-member `s6e11-oof-bank` (`ext/ds5b`; 218 members after dedup) | 0.952631 | below v7; without the bank 0.952666; C .003/.005 → .952578/.952622 → the extra bank members are noise; keep v7 |
| 11-05 | stacker variants on the cached v7 matrix (`src/pool_lab.py`, base reproduces 0.952666) | — | nest10 .952661, C .02 .952660, standardized cols .952397, random-subspace bag .95251, LM cols ×1.5/2/3 .952662/.952634/.952634, + masa² .952682 (+0.000016, noise), + top-5² .952583 → all null; plain LR C .01 stays |
| 11-05 | harvest ko6 (6 kernels since 09:00) | — | only georgymamarin re-run (same members as ko5); nothing new |
| 11-05 | naive-Bayes per-value leg (`src/nb_leg.py`, fold-safe smoothed value rates summed as log-odds), raw / + digit keys | 0.92505 / 0.90448 | pool_v7 gain (`src/pool_add.py`, cached matrix) −0.000007 / +0.000014 → absorbed; dead |
| 11-05 | within-fold rank-logit member transform (cached v7) | — | −0.00002 → null; global rank-logit stays |
| 11-05 | class-weighted stacker (balanced C .01 / C .001) | — | −0.00028 / −0.00005 → null |
PR-1 arms 4-5 (added 11:55, before any number, same bar): Kaggle `s6e11-lm-replica-ctl2` — arm 4 = no-init
GReaT lr 2e-4 ep10 (`_great_ep10`, the paired control for local arm 3); arm 5 = replica-e40 init, lr 5e-5,
14 epochs (`_great_r40_ep14`, does the low-lr arm just need more steps?).
| 11-05 | leave-one-source-out ablation (cached v7, 1 seed; noise ±0.00003) | — | only ds5_conv clearly carries signal (drop −0.000125); every other source/member within ±0.00006 → no pruning |
| 11-05 | orig-only GLM (the label formula; `src/orig_glm.py`, no train labels) lin / spline | train 0.93435 / 0.93205 | pool gain −0.000003 / −0.000012 → absorbed |
| 11-05 | kNN leg (k 100, rank-gauss nums + one-hot, ref = all pos + 120k neg reweighted; `src/knn_leg.py`) | 0.91899 | pool gain +0.000007 → absorbed |
| 11-05 | LM consensus column (mean of 5 LM rank-logits) replacing / added to the LM columns | — | −0.000023 / +0.000002 → null |
| 11-05 | ridge (squared-loss) stacker, alpha 1e2-1e6 | — | −0.0047…−0.0019 → LR loss stays |
| 11-05 | harvest ko7 (areebbb pool, megayak re-run, FT-transformer, DBSCAN, flaml) + alexchilton bank update (`ext/ds7`, `src/pool_add_dir.py`) | — | no new OOF members after dedup |
| 11-05 | **PR-1 arm 3** (replica-e40 init, GReaT, lr 2e-4, ep10, local) fold 1 | f1 **0.94823** | short ep10 .94846, masa .94888 → **FAIL** (bar 0.9494); pool_v7 fold-1 gain −0.000098, over base+masa −0.000016. Replica init at our lr does not help (lower train loss = memorises, does not generalise) |
| 11-05 | temperature-scaled LM scoring (ep10 f1 model, 40k, K=4; `src/lm_temp.py`), T .7–1.4 | solo .94541→.94593 (rises with T) | pool_v7 subset gain −0.00005 → −0.0001 (falls with T); pool_noLM same → dead: flatter LLR helps solo only |

**PR-2 (11-05 13:45, before the number): fixed-column-order Storyteller.** Arm: short-format label-first
distilgpt2 trained and scored in ONE column order (CSV order, `--fixed_order`, K=1), 5 epochs, fold 1, 30k
val subset. Reference: random-order ep5 f1 on the same 30k rows. Bar: solo ≥ reference + 0.0005 → full-fold
ep10 run. Prior ~15%: one factorisation concentrates capacity, but GReaT itself trained on random orders, so
the sampled data carry no preferred order and K-order averaging is lost.
| 11-05 | NB raw + NB dig + kNN + orig-GLM together in the pool | — | −0.000002 → null |
| 11-05 | **PR-2 fixed-column-order LM** (short, ep5, K=1, f1 30k) | 0.94358 | random-order ep5 K3 same rows 0.94351 → +0.00007 < bar +0.0005 → **FAIL**; corr .981 with ep5; one order with K=1 ≈ random orders with K=3 (cheaper scoring, same signal) |

**PR-3 (11-05 14:35, before the number): digit-spelled Storyteller.** Numbers written one character per token
(`--spaced_digits`: "1 3 7 1 . 3 7"), short format, label-first distilgpt2, ep5, fold 1 full val, K=3. Rationale:
a different view of the same density (the BPE LMs share number tokens with the generator; this one must learn
digit structure) → possibly decorrelated from masa/ours (rho ~.98). Bar: f1 solo ≥ 0.9468 (ep5 .94733 − 0.0005)
**and** pool_v7 fold-1 gain ≥ +0.0001 → full leg. Prior ~10% (less faithful to the generator's tokenisation).
| 11-05 | **PR-1 arms 1-2** (Kaggle; GReaT lr 5e-5 ep8, replica-e40 init vs none) fold 1 | f1 **0.94812 / 0.94802** | init effect +0.0001 (noise); both < bar 0.9494; pool_v7 gain −0.000065 / −0.000019 → **PR-1 FAIL**. Deotte's replica-init recipe does not transfer: the masa-style LM is at this kind's ceiling (~.9485-.9489 on f1) |
- 11-05 14:40: **Kaggle weekly GPU quota (30 h) exhausted** — local RTX 2060 only until the weekly reset.
| 11-05 | harvest ko8 (queyrusi two-stacks, longnguyen xgb) | — | submissions only, no OOF |
| 11-05 | **PR-3 digit-spelled LM** (short, ep5, f1 full) | f1 **0.94290** | < bar 0.9468 → **FAIL**; pool_v7 f1 gain +0.000020 (ep5 −0.000029), over base+masa +0.000015; **rho(masa) 0.956** vs ≈0.983 for every BPE LM → the most decorrelated LM so far |

**PR-4 (11-05 15:40, before the number): digit-spelled LM, 10 epochs** (`--spaced_digits --epochs 10`, f1 full, K=3).
Rationale: 3× more tokens per row → ep5 likely undertrained (final train loss above BPE ep5). Same bar as PR-3:
f1 solo ≥ 0.9468 **and** pool_v7 fold-1 gain ≥ +0.0001 → full 5-fold leg (local, ~2.5 h/fold → spans into tomorrow). Prior ~15%.
| 11-05 16:30 | harvest (spline-tree-rankstack update; others submissions-only) | — | no new members; LB top 0.95269 |
| 11-05 | **PR-4 digit-spelled LM ep10** f1 | f1 **0.94495** | ep5 .94290 → +0.002 from length, rho(masa) .964; pool_v7 f1 gain +0.000034 (over base+masa +0.000046) → **FAIL** (bar .9468 / +0.0001). Gain grows ~+0.000015 per doubling of epochs: ~3× short of the bar; digit-spelling avenue closed at ep5-ep10 |

### 11-05 hand-off
- **Best OOF + submitted: pool_v7 0.952670** (`src/pool_stack.py --ext <v5 dirs> ext/ko5 ext/ds5/s6e11-fraud-series-artifacts
  ext/ds5_conv`, C .01, dedup .9999, min_auc .93). Cached matrix for 5-min stacker/member tests: `results/pool_lab.npz`
  (`src/pool_lab.py cache|run`, `src/pool_add.py <member>`, `src/pool_add_dir.py <dir>`).
- Dead today (all pre-registered or cheap-screened): replica-init LM at lr 5e-5/2e-4 (PR-1), fixed-order LM (PR-2),
  digit-spelled LM ep5/ep10 (PR-3/4; most decorrelated LM, rho .96, but gain +0.00003), LM temperature, split
  logliks, NB, kNN, orig-only GLM, 12 stacker variants, goodpjw full bank (overfits), duplicate rows.
- Kaggle GPU quota exhausted until the weekly reset. Still in flight there: `s6e11-lm-replica-ctl2` (arms 4-5,
  decision-irrelevant now; log them when it completes: `kaggle kernels output alessandrosanvito/s6e11-lm-replica-ctl2`).
- What still moves the pool: new public same-fold OOF banks (ds5_conv batch +0.0001). Re-harvest every few hours. Next full rebuild should add `ext/ko10 ext/ko11_conv` (each ~+0.00003, below noise alone).
- **RESUME:** PR-6 (digit-spelled LM lr 5e-4 ep20, f1) runs overnight → read it first (command in PR-6). Untested own avenues: a digit-spelled
  GReaT-format LM; stacking at test time on refits only.

**PR-5 (11-05 17:45, before the number): digit-spelled LM, lr 5e-4, ep10** (≈ ep20 at lr 2e-4; on BPE LMs lr 5e-4
halved the epochs needed). f1 full val, K=3, no test. Same bar as PR-3/4: solo ≥ 0.9468 and pool_v7 f1 gain ≥ +0.0001.
Honest expectation: gain ~+0.00005 (extrapolating +0.000015 per doubling) → likely FAIL. Prior ~10%.
| 11-05 | **PR-1 arms 4-5** (Kaggle ctl2): arm 4 no-init GReaT lr 2e-4 ep10; arm 5 replica-e40 init lr 5e-5 ep14 | f1 0.94768 / **0.94903** | arm 5 = best fold-1 LM so far (> masa .94888) but < bar .9494 and pool_v7 gain −0.000082 (rho masa .987) → FAIL. Init effect at lr 2e-4: arm 3 − arm 4 = **+0.00055** (at lr 5e-5 ep8: +0.0001). Replica init is a real solo gain but the pool absorbs it (same kind as masa) |
| 11-05 19:00 | harvest ko10: sameershaikh digit-sequence CNN (3 members, solo .945, maxcorr .968) | — | pool delta −0.000031 → null; rest submissions-only |
| 11-05 | **PR-5 digit-spelled LM lr 5e-4 ep10** f1 | f1 **0.94610** | pool_v7 f1 gain **+0.000060** (ep10 lr 2e-4 +0.000034, ep5 +0.000020), rho(masa) .967 → FAIL (bar .9468 / +0.0001), but the only own lever whose pool gain rises monotonically with training |

**PR-6 (11-05 19:40, before the number): digit-spelled LM lr 5e-4 ep20** (`--spaced_digits --lr 5e-4 --epochs 20
--tag _spaced_ep20_lr5`, f1 full, K=3, no test; local, ~3.5 h → finishes ~23:30, resumable). Same bar: solo ≥ 0.9468
and pool_v7 f1 gain ≥ +0.0001 → full 5-fold leg. Expectation from the trend: gain ~+0.00009 → coin flip at best. Prior ~25%.
Read with: `python src/lm_pool_eval.py pool_v7 _lm_distilgpt2_spaced_ep20_lr5 _lm_distilgpt2_spaced_ep10_lr5`.
| 11-05 21:00 | harvest ko11: denpugovkin joint-gains GLM/4-leaf (5) + logreg v2 (parquet → `ext/ko11_conv`) | — | pool delta +0.000031 (< 1 sd) → not submitted; include in the next full pool rebuild |
| 11-05 21:15 | pool_v9 = v7 sources + ko10 + ko11_conv (178 members) | 0.952662 | ≈ v7 (−0.000008) → not submitted; pool_v7 stays the best |
| 11-05 | **PR-6 digit-spelled LM lr 5e-4 ep20** f1 | f1 **0.94627** | pool_v7 f1 gain **+0.000001** (ep10 lr5 +0.000060), over base+masa +0.000017, rho(masa) .957 → **FAIL**; the rising-gain trend broke at ep20 (more training = more masa-like solo, less unique). Digit-spelled avenue closed |

## Day 6 (2026-11-06)
- 08:42 PC rebooted again at 23:25 (PR-6 had finished at 23:12). Session 13:20, deadline for today's window 22:00.
| 11-06 13:50 | harvest ko12 (21 kernels since 21:00: longnguyen xgb_v6 ×6, dhananjayk part 4 blends, masa OOF stack, mikhailnaumov, kava1, yekenot RealMLP csv → `ext/ko12_conv`) | — | pool delta −0.000036 (ko12) / −0.000011 (ko12_conv) → null |
| 11-06 | harvest datasets: masa TabPack MLP bank (0.94402, same folds; `ext/ds12_conv`) | — | pool delta −0.000002 → null. dosomethingbetter GPT-2 replica/story weights not used (training data unknown → leak risk) |
| 11-06 | label autocorrelation along id (lags 1-100), 10k-block fraud-rate sd vs binomial | ≈0 / .00121 vs .00128 | no generation-order signal; dead |

**PR-7 (11-06 14:00, before the number): EBM on raw + digit keys** (`ebm_leg.py --digits`: per float column
first/second decimal, #decimals, int length, leading and last int digit as written in the CSV = 36 label-free
categorical keys; EBM handles them natively, so no target encoding and no fold leak). Rationale: the two own
findings that moved anything were the GA2M structure (EBM best own tree-free leg 0.94846) and the
generator's digit fingerprint (public digit-TE trees 0.9515); they have never been combined in one GA2M.
Fold-1 pilot, inter 30, bags 4, jobs 4. **Bar:** pool_v7 fold-1 gain ≥ +0.0001 (`lm_pool_eval.py pool_v7
_ebm_i30_dig`) → full 5-fold leg. Honest expectation: solo ~0.950-0.951 (between EBM and digit trees),
gain ≈ 0 because the pool holds GLM-boost digit models (same additive kind) → likely FAIL. Prior ~15%.

**PR-8 (11-06 14:05, before the number): discriminatively fine-tuned Storyteller** (`src/lm_disc.py`). Start from the
ep10 fold-1 generative LM; train its Bayes score s(x) = log P(x|1) − log P(x|0) + prior directly with BCE on y
(+ 1.0 × generative NLL as regulariser, lr 2e-5, bs 32, 1:3 pos:neg, 3 passes over positives), on rows the
generative model never saw: fold-1 val, cross-fitted in two stratified halves (fit A → score B and back).
Paired reference: the untouched ep10 model on the same rows/orders (K=3). Rationale: every LM so far is a pure
density fit and the pool absorbs them (same kind as masa); a conditional-likelihood objective shapes the LLR
where the classes overlap, which a density fit does not target. **Bar:** pool_v7 fold-1 gain ≥ +0.0001
(`lm_pool_eval.py pool_v7 _lm_distilgpt2_disc`) **and** disc solo ≥ gen solo → full leg (cross-fitted per fold).
Honest expectation: ~1.2k positives per half is little for 82M params; solo ±0.001, gain ≈ 0. Prior ~15%.
| 11-06 | **PR-7 EBM raw + 36 digit keys** f1 (10 min, 4 jobs) | f1 **0.94724** | raw EBM same seed-class .94706 → digits +0.0002 solo; pool_v7 f1 gain **−0.000014** (over base+masa +0.000009) → **FAIL**. Low-card digit keys barely help a GA2M; the public digit signal lives in high-card per-value TE (int part, token tries), already in the bank |
| 11-06 | **PR-8 discriminative fine-tune of the ep10 LM** (BCE on LLR + gen NLL, cross-fitted fold-1 val halves) | f1 **0.94714** | paired gen 0.94846 → −0.0013 (both halves lower: .94949/.95087, .94497/.94610); pool_v7 gain −0.000023 → **FAIL**. 1.2k positives per half overfit 82M params; the conditional objective does not add a new kind |
| 11-06 | public-member test-file audit (cached v7): corr(member, consensus) test − OOF; OOF-vs-test logit KS | — | no member drops on test (min −0.0011; median +0.002 = fold-averaged test preds are smoother) → no misaligned/broken test files. megayak per-value TE bank (9) has test on another scale (KS .89) — harmless under rank-logit |

**PR-9 (11-06 15:05, before the fold-1 number): factorization machine over value tokens** (`src/fm_leg.py`; full values,
int part, first decimal, int+d1, leading 2 digits, #decimals, last 2 decimals; rare <20 → per-field rare). Tuned on
**fold 2** only (solo: high-card tokens overfit; best .9425 dropping full/ipd1/last2 tokens, .9385 with AdamW wd 10 on
all tokens). Read on fold 1, 2 seeds, both configs. Bar: pool_v7 f1 gain ≥ +0.0001. Expectation: ≈ LR-level solo → absorbed. Prior 5%.
| 11-06 | **PR-9 FM over value tokens** f1 (2 seeds) | drop-highcard **0.94305** / wd10 0.93916 | pool_v7 gain −0.000052 / −0.000030 → **FAIL**. Per-value signal needs TE-style shrinkage; an FM's L2/decay overfits high-card tokens, and without them it is an LR |
| 11-06 15:15 | harvest ko13 (queyrusi part 8 = submissions; nikitachubai LGBM .94886 → `ext/ko13_conv`; lourens GLM-CatBoost = holdout split, not our folds) | — | pool delta +0.000010 → null |
| 11-06 | **pool_v7 residual scan** (honest OOF, 1-param recalibrated): 493 marginal cells (raw bins + digit keys), 61.5k pairwise cells, exact-value + int-part cells of every high-card column, var = Σq(1−q) | max\|z\| 1.82 / 3.96 (null ≈ 3.0 / 4.7); per-value χ²/df ≤ 1 | **no marginal, pairwise or per-value residual structure** — the pool is calibrated everywhere a cell-level lever could live. Same instrument on our ep10 LM alone: z up to +8.7 (customer_age, flags) → it does detect structure |
| 11-06 | per-member leak audit: χ²/df of OOF residuals in (fold, exact value) cells of the 6 high-card floats | most public members 0.99-1.03, ours LM 1.01 / EBM 1.04; under-dispersed only the 10-fold / other-fold members (goodpjw gb10_* .93-.97, sadam v6 pairs .93) → cross-fold neighbours, per-row honest; pool_v7 0.912 inherits it | **no leaky member to prune**. (Aggregating cells over all folds is biased low for any honest cross-fitted TE — the per-fold cell is the right test) |

**PR-10 (11-06 15:15, before the number): discriminative fine-tune on fold-train rows** (`lm_disc.py --fit_on train`):
same objective as PR-8 (BCE on the LLR + 1.0 × gen NLL, lr 2e-5, bs 32, 1:3) but fit on all 9.3k fold-1 train positives
+ the ~75% of fold-1 train negatives the generative ep10 fit never saw, 1 pass over positives; score fold-1 val, K=3.
PR-8 failed on data size (1.2k positives per half); this has 8× the positives at the cost of positives the generative
model already fit (their LLR is inflated → small gradients there). Paired reference: ep10 f1 0.94846. Bar: solo ≥
0.94846 and pool_v7 f1 gain ≥ +0.0001. Prior ~10%.
| 11-06 | **PR-10 disc fine-tune on fold-train rows** (9.3k pos + unseen negs, 1 pass) f1 | f1 **0.94793** | paired ep10 0.94846 → −0.0005; pool_v7 gain −0.000027 → **FAIL**. Discriminative-LM avenue closed (val-halves and train-rows both lose) |
| 11-06 | non-negative LR stacker (L-BFGS-B, cached v7) | 0.952067 | free LR 0.952675 (78 negative coefs, Σneg −2.85 vs Σpos 4.23) → negative weights carry −0.0006 of real signal; free-LR combination spread test sd 2.49 vs OOF 2.50 → no test-side blow-up; keep free LR |

**PR-11 (11-06 15:55, before the number): K=16 column orders on the full fold 1** for the ep10 LM (`lm_rescore.py
_lm_distilgpt2_ep10 --k 16 --sub 139992`, logsumexp). The 11-04 K=16 read used 40k rows (gain resolution ~±0.0001,
i.e. could not see the size of effect that matters now); LMs carry the pool's largest weights (masa .36, ep20 .19,
ep10 .13). Instrument: `lm_pool_eval.py pool_v7` on the K=16 vs the stored K=3 f1 scores (paired, same model).
Bar: K16 − K3 pool_v7 f1 gain ≥ +0.0001 → rescore ep10/ep20 val+test at K=16 for all folds (~8 h GPU, overnight). Prior ~15%.
| 11-07 | **PR-11 K=16 vs K=3 column orders, ep10 LM, full fold 1** (same model, paired) | K3 0.94829 / K16 **0.94855** | pool_v7 f1 gain K16 −0.000035 vs K3 −0.000039 → **+0.000004 ≪ +0.0001 → FAIL**. More orders sharpen the solo, not the pool |

## Day 7 (2026-11-07)
- PC rebooted again overnight (shutdown 23:24). Session 09:50 → 22:00.

**Screen S7-1 (11-07 09:55, before the number): segment-interaction LR stacker** on cached pool_v7 (top-20 |w| members ×
segment indicators + segment intercepts; segments: any ".0" float, #".0" floats, channel, auth_method, card_type).
Nest seed 7 only, paired vs base. Bar: ≥ +0.0001 → confirm on 3 seeds. Expectation: pool already calibrated along the
artifact axis and categoricals (residual scan 11-06) → ≈ 0. Prior 5%.

**PR-12 (11-07 10:10, before the number): drop column-name tokens from the LM Bayes score** (`src/lm_rescore_names.py
_lm_distilgpt2_ep10 --fold 1 --k 3`). Our LLR sums every body token incl. " name" tokens, but column order is our own
shuffle → log P(name | label, prefix) has zero true label signal; its label-conditional part is fit noise in the LLR.
megayak's public LM masks names out ("column tokens are inputs, never targets"). Same model/rows/orders, paired.
**Bar:** nonames − names pool_v7 f1 gain ≥ +0.0001 (`lm_pool_eval.py pool_v7`) → rescore val+test for ep5/ep10/ep20
all folds (~1.5 h GPU each). Expectation: name-term LLR sd small vs LLR spread → solo +0.0001..0.0005, pool gain mostly
absorbed but the masa-decorrelation could help. Prior 20%.
| 11-07 | **S7-1 segment-interaction LR stacker** (cached v7, nest seed 7, base 0.952646) | dot0 −0.000021, dot0n −0.000041, channel −0.000042, auth_method −0.000150 | **FAIL** — segment-specific member weights only add variance; the pool's combination is uniform across segments |
| 11-07 | **PR-12 drop column-name tokens from the LM score** (ep10 f1, same orders, K=3) | names 0.94842 / nonames **0.94840** | name-term LLR sd 0.042 (tiny vs LLR spread); pool_v7 gain −0.000036 vs −0.000035 → **+0.000001 → FAIL**. Note: re-drawing the K=3 orders alone moves the pool gain by 3e-5 (stored −0.000003) = the LM order-noise floor |

**PR-13 (11-07 10:25, before the number): pseudo-likelihood Bayes score** (`src/lm_pll.py _lm_distilgpt2_ep10 --fold 1`,
full fold 1, ~2 h GPU). Same saved ep10 model; for each column c put c last (others random) → log P(x_c | x_-c, y);
PLL-LLR = Σ_c [lp(c|1) − lp(c|0)]. A different estimator of the class contrast than the prefix-chain LLR every public LM
uses (it weights each column by its full-context conditional, not its position in a chain) → plausibly different errors.
By-product: chain LLR at K=24. **Bar:** PLL pool_v7 f1 gain ≥ +0.0001 (`lm_pool_eval.py pool_v7 _lm_distilgpt2_ep10_pll`)
→ score ep5 all folds + test. Expectation: solo below the chain LLR (PLL double-counts dependence), rho(masa) ~.95;
gain likely ≤ +0.00005. Prior 10%.
| 11-07 10:15 | harvest ko14 (25 kernels since 11-06 14:00) + ds14 (goodpjw artifacts 11-07, megayak target-first LM, alexchilton frozen banks, amanatar rank3, nina 03) | — | 4 new members after dedup (megayak glm_boost_c/raw/cnt, kava1 catboost_v7) → pool_v7 delta **−0.000011** → null. megayak LM bank has only folds 0-1 (NaN elsewhere) → not poolable yet |
| 11-07 | goodpjw wide stack (200 members, nested OOF 0.95250) as one pool_v7 member | — | maxcorr .991, delta **−0.000037** → null (it is our pool's twin) |

**PR-14 (11-07 10:50, before the number): class-specialist fine-tune** (`src/lm_specialist.py _lm_distilgpt2_ep10 --fold 1
--epochs 2 --lr 2e-5`). Copy A of the ep10 f1 model fine-tuned on the 9.3k fold-train positives only (prefix 1); copy B
on an equal number of fold-train negatives the generative fit never saw (prefix 0); LLR = log P_A(x|1) − log P_B(x|0).
Rationale: in the joint model log P(x|1) is fit from 1.7% of the tokens and shares all capacity with the negatives; a
short specialist pass sharpens the minority conditional without a discriminative objective (PR-8/10 lost to overfit of
BCE). Also reported: positive specialist only (A vs joint for y=0). Paired ref = joint model, same rows/orders, K=3.
**Bar:** pool_v7 f1 gain of spec (or specpos) − specref ≥ +0.0001 → full leg (5 folds; ep5 models are all local).
Expectation: positives already fit 10 epochs in the joint model → A overfits them further; solo ±0.0003. Prior 10%.
| 11-07 | **test-side audit of pool_v7 vs the public wide stack** (1 − Spearman; OOF vs test, against common members gb_bag5 / masa GPT-2 / our LM ep10 / ebm_dig) | ours oof→test .0127→.0085, .0284→.0270, .0285→.0237, .0228→.0130; wide .0097→.0146, .0246→.0316, .0309→.0325, .0215→.0191 | our stack moves *closer* to members on test (fold-averaged members are smoother) = consistent; goodpjw's wide stack moves *away* on test → the extra ours-vs-public distance on test (.0099 vs .0033 OOF) is their test-side noise (10-fold OOF vs refit test mismatch), not ours. pool_v7's test side is sound; public LB ranks above us need not transfer |
| 11-07 | member OOF-vs-test structure scan (R² of each member on all others, fit on OOF, applied to test; full-data C .01 fit) | LMs: unexplained var OOF/test .035/.016 (ep20), .021/.016 (masa), .014/.005 (ep10) | ⚠️ `results/pool_lab_w_free.npy` stores the **intercept LAST** (not first) — reading it with `[1:]` shifts names by one (a "realmlp_s42 w −6.8" scare was the intercept; true w −0.001). Real finding: LM members are 2-3× noisier on OOF (1 model, K=3) than on test (5 models × K=3) → the stacker is attenuation-biased *against* LMs on test (conservative, not harmful). Dropping realmlp_s42: −0.000011 OOF, test distance .00065 → irrelevant |
| 11-07 | megayak target-first GPT-2 LM bank (compact format, names masked; folds 1-2 only), single-logit gain over pool_v7 | f1 .94851 / f2 .95068 | gain −0.000131 / −0.000034, rho(masa) .984/.982 → null (masa's kind); no need to wait for its other folds |

**PR-15 (11-07 11:35, before the number): negative-quarter LM ensemble** (Kaggle `s6e11-lm-negq`, 2× T4; weekly GPU
quota has reset). Every own LM (ep5/ep10/ep20) was fit on the *same* 25% negative subsample (rng 1000+k, first draw), so
they share their training negatives. New `lm_leg.py --neg_quarter q` fits the disjoint quarter q (q=0 = original). Fold 1,
ep10 recipe (lr 2e-4, bs 64, K=3, same val orders as ep10), quarters 1 and 2. Read: avg(q0,q1,q2) LLR vs q0 alone,
`lm_pool_eval.py pool_v7`. Rationale: 3× the distinct negatives at equal per-model compute — data, not just a seed
(all-negatives single model at equal compute failed 11-04; this is 3× compute). **Bar:** avg pool_v7 f1 gain − q0 gain
≥ +0.0001 → q1-q3 for all folds (~8 kernel-runs). Expectation: solo +0.0005 (ensemble), pool mostly absorbed (masa and
the 3 own LMs already average). Prior 15%.
| 11-07 12:15 | harvest 15: alexchilton oof-predictions update (ds15), denpugovkin less-freedom GLM (parquet → `ext/ko15_conv`, same folds), hirofumitsuda, malyshev fusion, giannhs | — | ds15/ko15: 0 new after dedup; ko15_conv 3 new → delta **−0.000007** → null |
| 11-07 | **PR-13 pseudo-likelihood LM score** (ep10 f1, each column last, full fold) | PLL solo **0.93067**, K=24 chain 0.94852 | PLL rho(masa) **.912** (most decorrelated LM-derived score yet) but pool_v7 gain −0.000025; 24 per-column PLL terms as stacker features −0.00025/−0.00028 (C .01/1) → **FAIL**. Full-context conditionals double-count dependence (solo −0.018); decorrelation without strength again |

### 11-07 status (12:35)
- Best OOF + submitted is still **pool_v7 0.952670**; its test side is sound (audit above). LB top 0.95322 (sihaoli666).
- Kaggle weekly GPU quota has reset (probe ran on T4 11-07). In flight: `s6e11-lm-negq` (q1, q2 fold 1) and
  `s6e11-lm-negq-b` (q3 fold 1, q1 fold 2 + test) for PR-15 → download with
  `kaggle kernels output alessandrosanvito/s6e11-lm-negq -p kaggle_out/negq` into `results/_lm_distilgpt2_ep10_q*/`.
- Local GPU: PR-14 class specialists (`logs/lm_spec_f1.log`).
| 11-07 | epoch-trend read at pool level, f1 (standard format): ep5_lr5 / ep10_lr5 (≈ep20) / ep20 | solo .94793 / .94738 / .94750 | pool_v7 gain +0.000005 / −0.000014 / −0.000061 → past ~ep10-equivalent the single LM overfits; **no ep40 run**. The single-model LM ceiling is reached; only data-diverse LM ensembles (PR-15) remain on this axis |
| 11-07 | **PR-14 class-specialist fine-tune** (ep10 f1; A on 9.3k pos, B on 9.3k unseen negs, 2 ep, lr 2e-5) | ref 0.94836 / spec **0.94545** / pos-only 0.94736 | pool_v7 gain −0.000035 / −0.000034 (ref ≈ −0.00003) → **FAIL**. Single-class fine-tuning drifts each conditional away from the shared calibration the LLR needs (solo −0.003); decorrelated (rho .968) but weaker |
| 11-07 | **PR-15 negative-quarter LM ensemble** f1 (Kaggle; q1, q2 ep10 on disjoint negative quarters; q0 = stored ep10) | q1 .94869 / q2 .94851; avg(q0,q1) .94892; **avg(q0,q1,q2) .94902** (+0.00056 solo) | inter-quarter corr .9917 (= seed-level); pool_v7 gain avg012 −0.000030 vs q0 −0.000003 → **FAIL**. More distinct negatives sharpen the solo LM exactly like a seed bag, and the pool already holds that (masa + ep5/10/20). q3 (Kaggle negq-b) not needed; speculative local q1-f3 run stopped |

**Screen S7-2 (11-07 13:55, before the number): clustered-member stacker** on cached pool_v7: hierarchical clustering of
members on |corr| (average linkage), each cluster collapsed to its mean rank-logit, LR C .01 on cluster means
(thresholds .995/.99/.98), plus "means + all members" at C .01. Paired vs base, 3 nest seeds. Bar ≥ +0.00008 (2 sd).
Expectation: the free LR already shrinks within near-duplicate groups via L2 → ≈ 0 or slightly negative. Prior 5%.
| 11-07 | **S7-2 clustered-member stacker** (avg-linkage on \|corr\|; cluster-mean columns) | .995: 84 cl. −0.000158 / +members −0.000001; .99: 51 cl. −0.000224 / +0.000005; .98: 28 cl. −0.000523 / −0.000007 | **FAIL**. Collapsing even corr>.995 near-duplicates costs 0.00016 → the differences *between* near-duplicate members carry real signal (cf. 11-06 negative weights worth 0.0006); the free LR over all members is the right combiner |
| 11-07 14:10 | harvest 16: lucifer19 golden-signal v5/v8 (3-fold own split, digit/token TE; npz → `ext/ko16_conv`), denpugovkin train-verify GLM/tree (parquet), sometimessubodh xgb, dhananjayk wide stack 18 | — | 10 new (gs_v8 maxcorr .980 = most decorrelated) → pool_v7 delta **−0.000027** → null. Note: never `np.load(..., allow_pickle=True)` on downloaded files (code execution) — the classifier blocks it; plain arrays load without it |

**Screen S7-3 (11-07 14:15, before the number): pairwise-ranking stacker** (AUC surrogate) on cached pool_v7: within each
inner train split, every positive paired with 20 random negatives; LR without intercept on ±(x_pos − x_neg), C ∈
{.01, .1, 1}; scored on the inner val split; same nest seeds (7, 13, 99) as lr_stack. Also 0.5·rank(pair) + 0.5·rank(LR).
Bar ≥ +0.00008 (2 sd) over base. Expectation: log-loss LR and pairwise LR agree for near-logistic signal → ≈ 0. Prior 7%.
| 11-07 | **S7-3 pairwise-ranking stacker** (20 negs/pos, LR on ±differences, no intercept; nest seeds 7/13/99) | C .01 / .1 / 1: −0.000222 / −0.000479 / −0.000535; 50/50 rank mix with LR −0.000004 | **FAIL**. The log-loss LR beats the AUC surrogate (a pairwise fit sees only 20 negatives per positive, and the full negative ranking matters) |

### 11-07 hand-off (14:30)
- **Best OOF + submitted: pool_v7 0.952670** (unchanged). Test side audited sound vs the public wide stack.
- Dead today (all pre-registered, fold-1 or cached-matrix reads): K=16 orders (PR-11), name-token masking (PR-12),
  pseudo-likelihood score (PR-13), class specialists (PR-14), negative-quarter LM ensemble (PR-15), epoch trend past
  ep10-equiv, segment-interaction stacker (S7-1), clustered-member stacker (S7-2), pairwise-ranking stacker (S7-3),
  megayak LM bank, goodpjw wide stack as a member, harvests 14/15/16 (all ≤ 0).
- **The LM axis is exhausted at pool level**: every LM change that raises solo AUC (orders, data, epochs, ensembles)
  is absorbed (masa + ep5/10/20 already average it); every LM change that decorrelates (PLL, specialists, digits)
  loses too much solo. Only a *new kind* or new public banks can move pool_v7.
- Kaggle GPU quota reset Sat 11-07 (~4.5 h used of ~30). Kernel `s6e11-lm-negq-b` (q3 f1, q1 f2) still running; not
  needed after PR-15 FAIL.
- Tools added: `lm_leg.py --neg_quarter`, `lm_rescore_names.py`, `lm_pll.py`, `lm_specialist.py`.
| 11-07 14:35 | **pool_v10** = v9 sources + ko12, ko12_conv, ko13_conv, ds12_conv, ko14, ds14 (goodpjw, frozen), ko15_conv, ko16, ko16_conv (drop wide_stack) | 0.952615 | −0.000055 vs v7 at C .01 → not submitted; C re-tune on the v10 matrix next |
| 11-07 | pool_v10 C re-tune (197 members, cached `results/pool_lab_v10.npz`) | C .02 .952613 / .01 .952615 / .005 .952609 / .003 .952585 / .002 .952529 | flat-to-worse at every C → the 26 extra members are noise for the free LR; **pool_v7 stays best** (171 members). Harvest 17 (gaurav TabPFN chunks = no output, lucifer v13 = stacks/blends only, susilnayak = submission) → nothing to add. `results/pool_lab.npz` restored to the v7 matrix |

**Screen S7-4 (11-07 14:45, before the number): importance pruning of pool_v7 members** (cached v7). Importance =
|coef| × sd(column) from the full C .01 fit; drop the bottom k ∈ {20, 40, 60, 90} and re-run lr_stack (3 nest seeds).
Selection uses the full-data fit → mildly optimistic; bar ≥ +0.00008 (2 sd) to adopt. v10 showed extra members cost
−0.00005, so pruning could recover ~that. Prior 10%.
| 11-07 | **S7-4 importance pruning of pool_v7** (drop bottom-k by \|coef\|·sd of the full fit) | k 20/40/60/90: +0.000032 / +0.000023 / +0.000017 / +0.000029 | below the +0.00008 bar (and optimistic: importances from the full fit) → not adopted. But the bottom 90 of 171 members carry **nothing**: an 81-member pool equals v7 → a simpler finals hedge candidate (`pool_v7_p81`, build with nested importance selection if used) |

**Screen S7-5 (11-07 15:00, before the number): class-conditional latent-class mixture** (`src/lcm_leg.py`, fold 1):
P(x|y) = Σ_k π_k Π_j θ_kj(x_j), numerics in 32 fold-train quantile bins, cats/bools as codes; EM (K0 64 on a 25%
negative subsample, K1 16 on all positives, Dirichlet α 1, 40 iters); score log P(x|1) − log P(x|0). A generative
density that is neither an LM nor independent (NB 0.925 was absorbed). Bar: pool_v7 f1 gain ≥ +0.0001 → 5 folds.
Expectation: solo 0.93-0.94, rho(pool) low, absorbed like NB/PLL. Prior 5%.
| 11-07 | **S7-5 latent-class mixture leg** (`src/lcm_leg.py`, f1) K0 64/K1 16, 32 bins; K0 200/K1 32, 64 bins | solo **0.93387** / 0.93171 | rho(masa) .89; pool_v7 gain −0.000040 / +0.000001 → **FAIL**. Non-LM generative density beats NB (.925) but is too weak; more components overfit the 9.3k positives |
| 11-07 15:20 | harvest 19: lucifer19 shadow-vote v14 | — | no OOF files (submission only) → nothing to add |
| 11-07 17:05 | harvest 20: areebbb GLM-boost + residual MLP pool | — | submission only, no OOF → nothing to add |
| 11-07 20:15 | harvest 23: megayak target-first GPT-2 LM bank **complete** (5 folds; `ext/ds23/megayak-lm`), megayak shallow-tree stack re-run | LM solo **0.95043** (> masa .95003) | maxcorr .982; pool_v7 delta **+0.000039** (~1 sd) → not submitted; include in the next rebuild (candidate pool_v11 = v7 + megayak LM) |
| 11-07 21:00 | **pool_v11** = v7 sources + megayak complete LM bank (`ext/ds23/megayak-lm`) | **0.952705** | +0.000035 over v7 (< 1 sd, bar +0.0001) → **not submitted**; best OOF file on disk, finals candidate. Submit only when the next public bank batch stacks on top of it to ≥ +0.0001 over v7 |
| 11-07 21:10 | **pool_v11 submitted** (user asked; best OOF 0.952705, needed on the board to be selectable as a final) | | |

## Day 8 (2026-11-08)
- Session 15:30 → 22:00. LB top 0.95328 (강북구집돌이); goodpjw Part 12 (wide stack + megayak LM, nested 0.95252) LB 0.95298.
| 11-08 15:50 | harvest 25a: sometimessubodh 38-feature bank (12 members, `ext/ds25_conv/subodh`), mathsonchain 17 single models (same folds), goodpjw artifacts 11-07 23:52 (realmlp_*), + megayak LM | — | 28 new; pool_v7 delta +0.000031 vs megayak alone +0.000039 → **new banks −0.000008 = null** |
| 11-08 16:00 | harvest 25b: alexchilton shallow-tree-stack re-run (38 oof_hash members), yekenot RealMLP v2 (0.95012, csv → `ext/ko25_conv`) + megayak LM | — | 3 new; delta +0.000049 → **+0.00001 over megayak = null**. Others (goodpjw part 12, sameershaikh wide stack, malyshev, georgymamarin, denpugovkin, gaurav AutoGluon) = stacks/submissions only |

**PR-16 (11-08 16:10, before the number): top-k truncation evidence** (`src/lm_topk.py _lm_distilgpt2_ep10 --fold 1 --k 3`).
GReaT samples at top-k 50: a value token outside the generator's top 50 under label y's context cannot be emitted with y →
hard evidence the LLR sees only smoothly. Same ep10 f1 model, same orders as PR-12 (rng 777); per value token the rank of the
true token in the restricted vocab under each label; per row: #tokens with rank ≥ 10/20/50/100 per label (mean/min over
orders), max log-rank, #tokens out of top-50 under y but inside under 1−y. Read: LR on [pool_v7 logit, ep10 LLR, features]
vs [pool_v7 logit, ep10 LLR], inner 5-fold CV on fold 1. **Bar:** ≥ +0.0001 → score all folds + test (only the f1 model
is saved locally → would need retraining = Kaggle). Expectation: our short-format LM ranks are a poor proxy of the
generator's GReaT-format ranks under its unknown order; most of the information is already in the LLR. Prior 7%.
| 11-08 16:20 | harvest 25c: kava1 catboost v9 (6, .946), mikhailnaumov XGB2_12 (.9501) + megayak LM | — | delta +0.000028 (< megayak alone) → null |
| 11-08 | **PR-16 top-k truncation evidence** (ep10 f1, K=3, rng 777; 32 rank features) | LLR solo 0.94842; best single feature nout20_d auc .69 | base+LLR+feats: all C .1 **−0.000121**; best group nout20 **+0.000036**, excl +0.000035 → **FAIL** (bar +0.0001). Under the *true* label our LM still puts 0.58 tokens/row outside its top 50 (rank ≥ 100: 0.03) → its ranks are a loose proxy of the generator's top-k set under an unknown order; what signal there is already lives in the LLR |

**Screen S8-1 (11-08 16:50, before the number): today's banks on the importance-pruned pool** (`src/pool_pruned_add.py`).
v7 pruned to its top 81 members (S7-4: = v7), then megayak LM + harvest 25a/b/c members added unselected. Rationale: the
free LR over 171 members may drown small new signals that a leaner pool can use. Bar: pruned81 + new ≥ v7 + 0.0001
(selection on the full fit is mildly optimistic → only the new-member delta is clean). Prior 10%.
| 11-08 | **S8-1 today's banks on pruned-81 v7** (36 new after dedup) | pruned81 0.952695; + all new **0.952729** | per source: yekenot RealMLP v2 +0.000030, megayak LM +0.000026, subodh +0.000010, catboost −0.000008, mathsonchain −0.000021. All new = +0.000063 vs v7, i.e. +0.00003 over pool_v11 (and pruning selection is optimistic) → **FAIL** (bar +0.0001). Leaner pool does not unlock the weak banks. ⚠️ `lr_stack` drove load to 16 on 12 cores (BLAS threads) — run pool jobs with `OMP_NUM_THREADS=4` |

**PR-17 (11-08 17:35, before the number): non-GPT-2 pretrained Storyteller — SmolLM2-135M** (`lm_leg.py` now loads any
causal LM: `AutoModelForCausalLM`, `model.base_model`, fp32 weights). Same label-first short format / 25% negatives /
restricted softmax as ep5/ep10; SmolLM2's tokenizer writes every digit as its own token (`123.45` → 1,2,3,.,4,5) and it
was pretrained on a different corpus (FineWeb-Edu/code/math). Every LM in the pool is GPT-2-family (ours, masa, megayak);
PR-3/4's digit-spelled GPT-2 was the most decorrelated LM (rho masa .96) but GPT-2 never saw digit-split numbers in
pretraining. Kaggle `s6e11-lm-smollm` 2×T4, fold 1, `--val_sub 50000 --k_val 3 --no_test`: arm A ep3, arm B ep5 (lr 2e-4,
bs 64). Read: pool_v7 single-logit gain on the 50k subset, paired against ep10 (and ep5) GPT-2 on the same rows.
**Bar:** SmolLM gain − ep10 gain ≥ +0.0001 → full leg on Kaggle (~4 h/fold/GPU). Expectation: solo ≈ ep5 GPT-2, rho(masa)
~.96-.97, gain absorbed like PR-3/4. Prior 5%.

**Screen S8-2 (11-08 16:55, before the number): local re-stack of the contested region** (`src/pool_local.py`, cached v7).
Per nest split: global LR C .01; region = top q of the global train score (q .8/.9/.95); a local LR (C .01/.1) fit on region
rows only re-scores val region rows (mapped linearly onto the global scale). Rationale: the global log-loss fit is dominated by
easy negatives while AUC is decided where positives meet hard negatives. Bar ≥ +0.00008 (2 sd). Expectation: LR over near-
logistic members is already locally right; s6e7 cascade was null. Prior 5%.
| 11-08 | **S8-2 local re-stack of the top-q region** (cached v7, nest 7/13/99) | global 0.952666 | q .8/.9/.95 × C .01: −0.000017 / −0.000002 / +0.000007; C .1: −0.000096 / −0.000037 / −0.000009 → **FAIL**. The global LR is already right where positives meet hard negatives; a local fit only adds variance |
- PR-17 arms C/D — **DEFERRED** (Kaggle GPU slots both busy: v1 of s6e11-lm-smollm kept running after the v2 push; run only if A/B show promise) (same bar, same read; kernel `s6e11-lm-smollm-b` built): C = SmolLM2-135M lr 5e-4 ep3 (GPT-2: higher lr ≈ half
  the epochs); D = SmolLM2-360M lr 2e-4 ep1.5 bs 32 (capacity on the new family; GPT-2 124M = distilgpt2, so prior lower).
| 11-08 | **S8-3 test-side attenuation check** (`src/attenuation_check.py`; free LR fit on folds 2-5, fold 1 scored with the ep10 column = q0 vs avg(q0,q1,q2) quantile-mapped) | (a) 0.952099 / (b) 0.952106 | denoised LM input +0.000007; scaling the ep10 coef λ 1.2/1.5/2: −0.000013/−0.000033/−0.000070 → the 11-07 "attenuation against LMs on test" worry is immaterial; no correction |

**Screen S8-4 (11-08 17:25, before the number): GBDT residual over the pool members** (`src/pool_gbdt_resid.py`): LightGBM
(4/8 leaves, lr .02, min_child 2000/4000, ff .5, L2 10) boosted from the nested LR stack OOF (init_score) on the 171 v7
rank-logit members; outer 5-fold, inner 10% early stopping. Never tried at pool scale (day-3 GBDT meta over 9 legs lost
0.0005). Bar ≥ +0.00008. Expectation: no member × member structure left (residual scans clean) → early stop at ~0 trees. Prior 5%.
| 11-08 | **S8-4 GBDT residual over pool members** (init = nested LR OOF) | LR 0.952666 | 4 leaves −0.000032 (best_iter 1,1,75,255,9), 8 leaves −0.000067 → **FAIL**. Early stopping finds nothing in 2/5 folds; no member × member interaction left for a tree to use |
- PR-17 instrument calibration (before the number): on the 50k fold-1 subset (861 pos), the paired gain difference
  ep5 − ep10 GPT-2 = +0.000107 with row-bootstrap sd **0.000085** → the +0.0001 bar is ~1.2 sd; a pass is only a trigger
  to rescore the full fold 1 with the kept model (sd ~half), not a verdict.
| 11-08 17:20 | harvest 26: giannhs boosting-bagging-neurals (new), georgymamarin re-run, tigerpiotta EDA | — | no OOF files → nothing to add |
| 11-08 | S8-1 honest re-read: importance pruning selected **inside** each nest split (`src/pool_pruned_nested.py`) | v7 0.952666 / v7+36 new (free) 0.952702 / **nested-pruned81+new 0.952654** | pruning is worth −0.000012 when nested → S8-1's 0.952729 (and S7-4's "pruned81 = v7") carried ~+0.00008 selection optimism. Do not use full-fit importances for pool selection; no pruned finals candidate |
| 11-08 | C re-tune on v7 + 36 new members (incl. megayak) | — | C .005/.01/.02: +0.000020/+0.000036/+0.000031 vs v7 → flat; C .01 stays; nothing beyond pool_v11 |
| 11-08 19:05 | harvest 27: giannhs re-run (log only), sameershaikh wide stack re-run (members.csv: same 14 sources we already pool — goodpjw, alexchilton, sameershaikh, malyshev, lazyyeou, sadam, megayak, nilanjan, masa, queyrusi, yekenot, wguesdon), gaurav AutoGluon, baselines | — | nothing new to add |
| 11-08 | **PR-17 SmolLM2-135M Storyteller** (Kaggle 2×T4, fold 1, 50k-row subset, K=3; ~29 min/1k steps bs 64, 20 min scoring) | ep3 solo **0.94551** / ep5 **0.94633** (GPT-2 ep5 .94677, ep10 .94856 on the same rows) | pool_v7 gain −0.000025 / −0.000059 vs ep10 −0.000094, ep5 +0.000033 → paired vs ep10 +0.00007/+0.000035 (sd .000085), vs ep5 negative → **FAIL**. rho(masa) .958 = as decorrelated as the digit-spelled GPT-2 (PR-3/4) and, like it, weaker solo; gain falls with epochs. A digit-native pretrained tokenizer is the same story as spelling digits in GPT-2: a new view, not a stronger one. Arms C/D (lr 5e-4, 360M) not worth running. Models in `results/_lm_SmolLM2-135M_ep{3,5}/f1_model.pt` |

### 11-08 hand-off (20:00)
- **Best OOF + submitted: pool_v11 0.952705** (v7 + megayak LM). Every public nested CV is still below it (goodpjw Part 12
  .95252, sameershaikh wide ~.9525). LB top 0.95328; public LB noise ~7e-4 (goodpjw), so LB ranks above us need not transfer.
- Closed today (pre-registered): harvests 25-27 (36 new members, all ≤ +0.00001 over megayak), PR-16 top-k truncation
  evidence, PR-17 SmolLM2 (non-GPT-2 digit-native LM), S8-1 pruned pool (nested: −0.000012), S8-2 local re-stack,
  S8-3 test-side LM attenuation (immaterial), S8-4 GBDT residual over members, C re-tune.
- What this measured: the combiner is right (LR, C .01, all members; no local, interaction, pruning or nonlinear gain),
  and every new LM kind tried (tokenizer, pretraining corpus, scoring rule) trades solo strength for decorrelation at
  ~zero net. Untested classes that remain: a *stronger-solo* LM (megayak's format beat ours by +0.0005 solo — the only LM
  change that ever moved the pool was solo strength, ep2→ep5→ep10), and new public banks.
- Next session: re-harvest first (`kaggle kernels list --sort-by dateRun`, `kaggle datasets list --search s6e11 --sort-by
  updated`); measure with `src/pool_add_dir.py ext/ds23 <new dirs>` (subtract megayak's +0.000039). Kaggle GPU quota:
  ~7 h used this week (resets Sat). Run pool CPU jobs with OMP_NUM_THREADS=4.
| 11-08 21:15 | harvest 28: areebbb wide-stack re-run, lucifer v22, parth catboost, kospintr/kiza baselines; no new datasets | — | stacks/submissions/known weak members only → nothing to add. LB top 0.95328 (unchanged since 12:03) |

## Day 9 (2026-11-11)
- Session 09:00 → 22:00 (3 days since the last one). LB top 0.95369 (tine.sh agent); the public board is now led by
  **"ladders"** (goodpjw LM Ladder 0.95346, areebbb Three Ladders 0.95347): a 0.95340 file + LB-probed steps
  `A + 0.6(A − F) + 0.12(megaLM − F) + 0.06(LM7 − F)` in logit ranks. Their own authors report every step **loses on
  CV** (−1.5e-5 … −14.7e-5 on the wide-stack OOF) and tell readers to pair them with a CV-backed pick. Best public
  CV-backed numbers: amanatar "sovereign" 0.952572, goodpjw wide stack 0.952565 — still below pool_v11 0.952705.
| 11-11 09:30 | harvest 29 (datasets): megayak LM (OOF unchanged, only test re-scored), goodpjw `s6e11-oof-bank` (143 files) + sk20220623/alexchilton `s6e11-oof-predictions` + amanatar vault (`ext/ds29`, 51 new after dedup) | — | v7 + megayak + all new **−0.000020** (megayak alone +0.000039) → null. amanatar vault alone on v7+megayak (seed 7): s24 BPE-pair chain (solo .9434, maxcorr .944) −0.000010, trigen LM fusion −0.000069, 4 "control variates" −0.000087, 7 "vetoes" −0.000100 → null. goodpjw seed-7 compact LM: fold 0 only (f0 .947545) → not poolable yet; re-check |
- Deotte's s6e10 table (`cdeotte/kaggle-playground-solutions`): GPT-2 small target-first 0.962425, medium 0.962370,
  large 0.962360 → **a larger GPT-2 is not a lever**; label-anywhere small 24 ep 0.962452 was his best single, and the
  *same* model read target-last scored 0.960961 (our pure label-last Detective: 0.943 vs 0.948 label-first).
- Running downloaded scripts locally is blocked by the permission classifier (megayak's `lm_member.py`), so the
  compact format is re-implemented in our own `src/clm_leg.py` (one learned token per column, softmax over the 1,372
  used value tokens + END + 2 labels, rows assembled on the GPU; 67 tokens/row vs ~130 in `lm_leg.py`). Local RTX 2060:
  distilgpt2 bs 64 451 rows/s fit, gpt2 bs 32 204 rows/s (bs 64 OOMs at 6 GB).

**PR-18 (11-11 09:35, before the number): label-anywhere compact LM** (`src/clm_leg.py --label any`). The label is a
25th field at a uniform random position during the fit, so one model learns p(y | any prefix) *and* p(fields | y, prefix).
Three reads of the same fold-1 model, K=4 draws each: `first` (Storyteller LLR), `last` (Detective, a discriminative
read that has seen the generative objective — Deotte's s6e10 version lost only 0.0015 to the Storyteller, ours pure
label-last lost 0.005), `any` (label at a random position: prefix posterior + suffix LLR). distilgpt2, 25% negatives,
ep10, lr 2e-4, bs 64 = the recipe of our `_lm_distilgpt2_ep10` (f1 0.9484, K=3) → paired reference.
Read: `lm_pool_eval.py pool_v7 _clm_any_ep10_{first,last,any} _lm_distilgpt2_ep10`, plus first+last jointly.
**Bar:** best single read, or first+last together, pool_v7 f1 gain − ep10 gain ≥ +0.0001 → 5-fold leg (Kaggle T4s,
all negatives). Honest expectation: `first` ≈ 0.948, `last` ≈ 0.945-0.947, all three rho(masa) ≥ .96 and absorbed
(17 LM variants so far were); the only new thing is the Detective read from a jointly trained model. Prior 7%.
| 11-11 09:55 | harvest 29 (kernel outputs since 11-08 21:00, 24 kernels → `ext/ko29`, csv/npz → `ext/ko29_conv`, `ext/ko29_tab`): akmalshahbaz joint GLM + shallow GBDT (7), kava1 xgb_v12, yekenot RealMLP v3 (.95002), staesthetics LGB TE + Benford digits (.9429, maxcorr .960), herczeg TF MLP (.9423, maxcorr .952), zhenrui XGB, slimypunk TabPFN starter (5 folds, .94929, maxcorr .982) | — | 14 new + megayak: **+0.000007** (megayak alone +0.000039) → null. Rest (denpugovkin 5-reviews, georgymamarin, samanyu ladders/pair-risk, queyrusi two stacks, malyshev fusion, kazuhiroyogo) = submissions/stacks only |
| 11-11 | **ladder move on our own OOF** (fold 0, logit ranks): pool_v11 + w·(LM − pool_v11) for megayak LM / goodpjw seed-7 LM (not in our pool) / their average | w .03/.06/.12/.2: mega −0.000039/−0.000081/−0.000176/−0.000328; lm7 −0.000027/−0.000062/−0.000148/−0.000298; avg2 −0.000032/−0.000068/−0.000152/−0.000287 | stepping toward an LM **loses at every step size**, also toward an LM the pool has never seen and toward the 2-seed average (the test-side denoising argument) → the public LM steps repair files that hold too little LM (Strike 10 carries ≈ −0.001 LM); pool_v11 already has the LM weight right. No ladder on our files |
| 11-11 | pool_v11 ⊕ amanatar sovereign (best public CV-backed stack, .952572; corr OOF .9965 / test .9946) rank-logit blend | w .1/.2/.3/.5: +0.000012/+0.000019/+0.000019/+0.000004 | null. Note for finals: the public 0.95340 ladder file correlates only **.9934** with pool_v11 on test — the public top and our stack are materially different files, so a ⊕ blend is a real hedge option for final #2 (no OOF exists for it; decide at finals time, deadline 11-30) |
- PR-18 arms on Kaggle 2×T4 (registered 09:52, before any number; kernel `s6e11-clm-pr18`, fold 1, same bar and read):
  **B** = compact `--label first` distilgpt2 ep10 (format control: compact vs our short-name `_lm_distilgpt2_ep10`, and
  first-read of a label-first fit vs of a label-anywhere fit); **C** = `--label any` with gpt2 small (bs 32, ep10).
  Instrument note: a fold-1 pilot can only resolve ≥ +0.0001. New `src/fold_member_eval.py` scores a column inside the
  full member matrix on the fold's rows (megayak's LM reads −0.00004 there, +0.00004 in the full pool; known-null
  variants q1/q2/r40/PLL read −0.00004…−0.00008) → use it next to `lm_pool_eval.py`; a pass needs ≥ +0.0001 on it.
| 11-11 | **public-LB noise for ladder-sized steps** (300 random 60k-row OOF samples ≈ the public 20%; paired AUC delta of two files) | sovereign + 0.12(megaLM − sov): full-OOF −0.000070, 60k sd **0.000069**; + 0.06: −0.000029, sd 0.000034; + 0.6(sov − newton) extrapolation: +0.000003, sd 0.000082; pool_v11 vs pool_v7: +0.000035, sd 0.000109; pool_v11 vs sovereign: +0.000133, sd **0.000237** (P(ours ahead on a public-size sample) 0.70); one file's AUC sd 0.0031 | every public ladder step (+0.00001…+0.00003 on the LB) is **< 1 sd** of its own public sampling noise → 0.95313 → 0.95347 is what ~10 accepted noise-selected steps look like; it is not evidence of signal. The public LB also cannot rank pool_v11 against the best public CV stack (0.6 sd); on the private 80% the same +0.00013 is ~1.1 sd. Finals stay CV-ranked |
| 11-11 | **learning curve in positives vs negatives** (XGB d3 raw, max_bin 2048, fold 1, best of 300-1500 trees) | pos 100% / 50% / 25% (9.35k / 4.67k / 2.34k) with all negatives: **0.94663 / 0.94489 / 0.94278**; with 25% of the negatives: 0.94607 / 0.94491 / 0.94287 | each halving of the positives costs ~0.002; 4× the negatives buys ≤ 0.0006 (0 below 9k positives) → **the task is positive-limited** (9.35k per fold; the generator itself saw 339). Consequences: negative subsampling in LM fits is nearly free; whatever uses the positives more efficiently (generative or hybrid objectives, label-free structure from the 440k unlabeled val+test rows) is the class with headroom; "more members" of a discriminative kind is not |

**PR-19 (11-11 10:15, before the number): label-anywhere LM + the unlabeled rows it will score** (`clm_leg.py --label any
--unlab_val`). In a label-anywhere fit the fields *before* the label are modelled label-free, so rows without a label
field are valid training sequences: no pseudo-labels (the 11-04 semi-supervised Storyteller sampled labels from a
teacher and lost 0.0005). Pilot = PR-18 arm A's recipe (distilgpt2, 25% negatives, ep10, fold 1) + all 140k fold-1 val
rows label-free (a full leg would add the test rows the same way). Rationale: the task is positive-limited (learning
curve above); the only untapped rows are the 440k unlabeled ones, and a hybrid objective is the one place they enter
without label noise. Paired reference: PR-18 arm A, same reads. **Bar:** any read's solo AUC ≥ arm A's same read
+ 0.0005, or `fold_member_eval.py` delta − arm A's delta ≥ +0.0001 → full leg. Honest expectation: the label-free
density of val rows mostly cancels in the LLR; `last` could gain from a better representation; ≈ 0. Prior 10%.

**PR-20 (11-11 10:15, before the number): faithful GReaT replica** (`src/replica_any.py`). The 11-04 replica was fit
label-first with OneCycle/wd .01 and peaked at AUC **0.9278** (e40) on 30k fold-1 train rows. be_great trains
differently: label = one more field at a random position, text `col is value, col is value`, HF-Trainer defaults
(lr 5e-5 linear decay, no warmup, wd 0), loss on every token incl. EOS padding; only *sampling* is label-first. New
script does exactly that on the 20k original rows (distilgpt2 = be_great's default, bs 16, 60 epochs, eval at 20/40/60;
label written `0`/`1` as in the original CSV). No train label is used → the replica's Bayes AUC on train rows is a
direct, CV-free fidelity measure (the true generator would be Bayes-optimal, ≥ 0.953). Same 30k rows as 11-04.
**Bar:** AUC ≥ 0.935 at any eval epoch (≥ +0.007 over the label-first replica) → (a) init of a natural-format fold-1
LM vs the r40-init arm (f1 0.94903), (b) its score as a pool member on the full fold. Below 0.935: replica fidelity is
not limited by the training protocol; close. Honest expectation: label-anywhere training spends 24/25 of the label's
positions away from the front → weaker label-first conditional per epoch; 0.92-0.93. Prior 15%.
| 11-11 | **fold-average vs full refit on the test side** (XGB d3 raw; hold out fold h, the other 4 folds play "train": 4 models on 75% each vs refits on 100%) | h=1: one 75% model 0.94564, avg of 4 **0.94627**, one refit 0.94608, 4-seed refit **0.94632**; h=2: 0.94859 / 0.94919 / 0.94900 / 0.94924 | one model gains +0.00044 from the extra 25% of the data (as the learning curve says), but averaging the fold models already recovers it (+0.00063); a seed-bagged full refit is only **+0.00005** above the fold average → test predictions = mean of the fold models lose nothing material; no refit pass over our legs |
- PR-19 runs on Kaggle (kernel `s6e11-clm-pr19`, pushed 11:00, before any PR-19 number). Its second GPU carries an
  LM learning-curve arm registered here: compact `--label first --pos_frac 0.5` (half the fold-1 positives, same
  negatives) vs PR-18 arm B (all positives) → how positive-starved the Storyteller is (XGB loses 0.0017 per halving).
| 11-11 11:10 | **PR-18 label-anywhere compact LM** arm A (distilgpt2, 25% neg, ep10, fold 1, K=4; fit 54 min at 451 rows/s, 12.6 min per read) | first **0.94827** / last (Detective) **0.94477** / any 0.94776 (ref `_lm_distilgpt2_ep10` 0.94846, K=3) | `fold_member_eval` deltas −0.000030 / −0.000048 / −0.000072, joint (3) **−0.000100**; `lm_pool_eval pool_v7` gains −0.000046 / −0.000009 / +0.000014 (ep10 −0.000003); rho(megayak) .982 / **.948** / .977 → **FAIL**. Label-anywhere training costs the Storyteller read nothing (compact any-fit = our label-first fit) and lifts the Detective read from 0.9432 (pure label-last) to 0.9448, but a jointly trained Detective is still −0.0035 solo and absorbed. (Instrument noise: the same column re-read with another BLAS thread count moved by 3e-5.) |
| 11-11 | megayak re-published `lm_test.npy` (OOF unchanged): new vs the 11-08 file pool_v11 used | Spearman .9988, other scale (sd .29 vs 2.25) | same models re-scored / more models; rank-level change = seed noise. Use the current file (`ext/ds29/s6e11-target-first-lm`) at the next pool rebuild; not worth a re-submission alone |
| 11-11 | **value-pair memorisation probe** (evgendvorkin's public EDA: balances are quasi-IDs of original rows, 84.8% of train balances occur in orig): exact co-match of 2 high-card floats (amount, hours, distance, balance) with one original row | match rate = shuffled-orig control for all 6 pairs (.0023/.0023, .0011/.0010, .0002/.0002, .0054/.0054, .0008/.0007, .0004/.0003); 139 train rows co-match a *positive* orig row: fraud 2.9% (4 positives) | **no pairwise memorisation**: the generator recombines exact values at chance rate, so an original row's label does not travel with its value pairs. Parent-row linkage closed (with 11-04 `proto_match`) |
| 11-11 13:10 | PR-20 faithful replica, interim (distilgpt2, label-anywhere natural text, HF defaults, restricted softmax; ~170 s/epoch + 11-14 min/eval) | e15 AUC **0.8544** (T .7 .8557); e30 **0.9253** (T .7 .9248) | the 11-04 label-first replica was .918 at e20 / .928 at e40 → same fidelity curve so far; bar .935 at e45/e60 still open |
| 11-11 13:35 | **PR-18 arms B/C** (Kaggle T4) — B: compact `--label first` distilgpt2 ep10; C: `--label any` gpt2-124M ep10 bs 32 | B **0.94898** (best own fold-1 LM; short-name `lm_leg` ep10 0.94846); C first 0.94764 / last **0.94587** / any 0.94813 | fold_member deltas B −0.000024; C −0.000095 / +0.000003 / −0.000041, joint −0.000044; lm_pool_eval gains all ≤ +0.000008 → **FAIL, PR-18 closed**. Compact format is +0.0005 solo over our short-name format (= megayak's edge), absorbed like every solo gain; gpt2-124M Detective .9459 > distilgpt2 .9448 but still absorbed |
- PR-20 arms on Kaggle (registered 13:40, before any of their numbers; kernel `s6e11-replica-any`): **B** gpt2-124M,
  same faithful protocol, 60 epochs, eval 20/40/60; **C** distilgpt2 lr 2e-4, 30 epochs, eval 10/20/30 (faster
  memorisation). Same CV-free fidelity read and bar (AUC ≥ 0.935 on the 30k fold-1 rows). A clear gap between base
  models (≥ +0.005 at equal epochs) would also say which GPT-2 the organisers used.
| 11-11 13:47 | **pool_v12** = pool_v11 sources with megayak's current LM file (`ext/ds29/s6e11-target-first-lm`) | 0.952705 (= v11) | test Spearman v11/v12 **0.99996** → the refresh changes nothing; not submitted. pool_v11 stays the submitted best |

**PR-21 (11-11 13:55, before the number): label-free field reconstruction features** (`src/recon_leg.py`; Deotte s6e8's
best channel, never tried here). For each of the 13 numeric fields: LightGBM (63 leaves, 300 trees) predicts the field
from the other 23 on train+test (no label), 5-fold cross-fitted over all 1M rows; features = residual and |residual|/
conditional-MAD per field (26 cols). Leg = XGB d3 (max_bin 2048) on raw + recon features, fold 1. Paired control: same
XGB on raw only. Rationale: the generator writes each value conditioned on the others (+ label); fraud rows come from a
339-positive fit, so their field-given-rest consistency may differ from negatives in a way trees on raw values cannot
express cheaply. **Bar:** `fold_member_eval.py` delta ≥ +0.0001 → 5 folds. Expectation: solo +0.0005 over raw XGB,
pool delta ≈ 0 (NB/LCM/PLL densities were absorbed). Prior 7%.
| 11-11 14:20 | **PR-21 label-free reconstruction features** (LGBM field-from-rest over train+test, cross-fitted; fold 1) | recon R² amount .50, txn_count .51, velocity .64, merchant_risk .35, hours .17, the other 8 fields ≈ 0 (independent of the rest); XGB d3 raw **0.94566** vs raw+recon **0.94355** | the recon features *hurt* solo (−0.0021: 26 noisy columns at colsample .5); fold_member delta −0.000052 (raw control −0.000016) → **FAIL**. 8 of 13 numerics are generated independently of everything else, and the 5 dependent ones carry no label-relevant inconsistency |
| 11-11 14:00 | **PR-19 label-anywhere + all 140k fold-1 val rows label-free** (Kaggle) | first **0.94766** / last 0.94471 / any 0.94769 (arm A without them: .94827 / .94477 / .94776) | every read slightly *lower*; fold_member deltas −0.000112 / −0.000022 / −0.000080, joint −0.000113 → **FAIL**. Label-free density of the scored rows adds nothing (the 11-04 pseudo-label version lost too): unlabeled rows are closed for the LM |
| 11-11 | LM positives learning curve (compact label-first distilgpt2 ep10, fold 1): 50% of positives vs all | **0.94772** vs 0.94898 | −0.0013 per halving (XGB d3: −0.0017) → the Storyteller is as positive-starved as trees |
| 11-11 14:00 | **PR-20 local** (distilgpt2 faithful replica) e45 | **0.92373** (T .7 .92324), down from e30 .92528 | peaked ≈ e30 at .925 < bar .935 → **FAIL** for distilgpt2 at lr 5e-5; stopped at e45. The be_great protocol reproduces the label-first replica's fidelity (.928) → protocol is not what limits it. Kaggle arms (gpt2-124M, lr 2e-4) still running |

**PR-22 (11-11 14:10, before the number): "gentle BCE" child** (Deotte s6e10 `gpt_hybrid`: one more epoch with generative
loss + 0.1 × BCE on the model's own Bayes readout; 0.962378 solo there, below its parent, but it earned stack weight).
PR-10 was the same objective at BCE:gen = 1:1 and lost 0.0005 solo. Here `lm_disc.py --fit_on train --lam 10` (Adam is
scale-invariant, so BCE + 10·gen ≡ gen + 0.1·BCE), 1 pass over the 9.3k fold-1 train positives, 1:3 negatives, lr 2e-5,
from `_lm_distilgpt2_ep10` f1; K=3. **Bar:** fold_member delta ≥ +0.0001 (ref: ep10 parent read the same way). Honest
expectation: solo ≈ parent ± 0.0003, absorbed. Prior 5%.
| 11-11 14:20 | harvest 30 (kernels since 08:05): nothing new with OOF. Read mathsonchain's "what worked" write-up: their finals = rank mean of two public wide stacks (CV .95262, "averages out the test-side variance of a single stack") | — | checked the same idea on ours: pool_v11 ⊕ goodpjw wide+LM stack (nested .952565, corr .9970) w .2/.3/.5 **+0.000008/+0.000005/−0.000013**; ⊕ sovereign +0.000019/+0.000019/+0.000004; ⊕ both +0.000014 → all < 1 sd → null. Our pool already contains their members; a mean of two stacks over the same members buys nothing on OOF. Keep as a possible finals hedge only (decide at the deadline) |
| 11-11 14:25 | **PR-22 gentle-BCE child** (ep10 f1 + 1 pass, gen + 0.1·BCE, lr 2e-5) | f1 **0.94729** (parent 0.94846) | fold_member delta −0.000032 (parent −0.000017) → **FAIL**. Discriminative pressure on the LLR loses solo at every weight tried (1.0: −0.0005, 0.1: −0.0012); closed. (The result landed 14:25 but my wait loop grepped for "auc" and missed "disc 0.94729" → GPU idle until 16:05; wait loops must match the script's actual final line or the process exit) |

### 11-11 status (16:10)
- **Best OOF + submitted: pool_v11 0.952705** (unchanged; pool_v12 = v11 with megayak's refreshed test file, Spearman
  .99996). Still above every public nested CV (best .952572). The public LB top (0.95369) is ladder-stepped files whose
  steps are each < 1 sd of public sampling noise and lose on OOF → not a target.
- Closed today: harvests 29-30 (65 new members, amanatar vault columns), ladder steps on our OOF, stack means with public
  wide stacks, PR-18 (label-anywhere compact LM, 3 reads × 2 base models), PR-19 (+ unlabeled rows), PR-20 local
  (faithful be_great replica .925), PR-21 (label-free reconstruction features), PR-22 (gentle BCE), pair memorisation,
  full refit vs fold average.
- Measured facts worth keeping: positive-limited task (−0.0013…−0.0017 per halving of positives, LM and trees alike);
  8 of 13 numerics are independent of all other fields (R² ≈ 0); compact LM format = +0.0005 solo but absorbed.
- In flight: Kaggle `s6e11-replica-any` (PR-20 arms B gpt2-124M / C lr 2e-4) → download with
  `kaggle kernels output alessandrosanvito/s6e11-replica-any -p kaggle_out/replica_any` and grep "AUC" in job*.log.
| 11-11 18:40 | harvest 31 (kernels 13:00-17:00): mzishran shallow trees + binned LR (6 members, .945-.947, maxcorr .980-.991, → `ext/ko31`); others no OOF | — | + megayak: **+0.000036** (megayak alone +0.000039) → null. LB top unchanged 0.95369 |
| 11-11 21:10 | **PR-20 Kaggle arms** (faithful be_great replica; CV-free fidelity on the same 30k fold-1 rows) | B gpt2-124M lr 5e-5: e20 .85503 / e40 .91462 / e60 **.92055**; C distilgpt2 lr 2e-4: e10 .91021 / e20 **.92468** / e30 .91945 | every arm peaks at **.920-.925** (local distilgpt2 lr 5e-5 e30 .92528; 11-04 label-first e40 .928) → **FAIL, PR-20 closed**. Neither protocol, base model nor lr moves an orig-only replica past ~.925-.928: the 20k original rows cap replica fidelity, so the generator itself cannot be rebuilt from the original data. T=0.7 scoring never beats T=1 |

### 11-11 hand-off (21:40)
- **Best OOF + submitted: pool_v11 0.952705** (unchanged all day; nothing new reached the +0.0001 bar, so no submission).
  pool_v12 (same, megayak's refreshed test file) is on disk, test Spearman .99996 to v11.
- Closed today, all pre-registered or cheap-screened: PR-18 (label-anywhere compact LM: first/last/any reads, distilgpt2
  and gpt2), PR-19 (+ unlabeled val rows), PR-20 (faithful replica, 3 arms, cap ≈ .925), PR-21 (label-free field
  reconstruction), PR-22 (gentle BCE), harvests 29-31 (~72 new public members), ladder steps on our OOF, means with
  public wide stacks, pair memorisation, fold-average vs refit.
- What the day measured: the task is positive-limited (every estimator loses 0.0013-0.0017 per halving of positives),
  and no estimator here uses the positives better than the pool. Public LB ladder steps are below their own sampling noise.
- Untested classes that remain: none cheap. Candidates with real cost: a 5-fold compact label-first LM (+0.0005 solo,
  fold-level delta −0.00002 → expected ≤ +0.00004 at pool level, below the bar); TFMs at full context (hardware-bound).
  Keep harvesting public banks every few hours (`kaggle kernels list --sort-by dateRun`; `src/pool_add_dir.py ext/ds23 <dirs>`,
  subtract megayak's +0.000039).
- Tooling added today: `src/clm_leg.py` (compact LM, label first/last/any, unlabeled rows, pos_frac, epoch checkpoints),
  `src/fold_member_eval.py`, `src/replica_any.py`, `src/recon_leg.py`, `kaggle_lm_build.py --src=`.
- ⚠️ `pkill -f <pattern>` from a Bash tool call can kill the tool's own shell (exit 144) when the pattern also matches
  the command line; kill by PID from `pgrep -f "[x]yz"` instead. Wait loops must match the script's real final line.

## Day 10 (2026-11-13)
- Session 14:30 → 22:00. LB top **0.95465** (Smart Manoj, no public notebook) / 0.95447 (Dharun MK); best public notebook
  0.95388 (areebbb "Bold, Then Bolder" = goodpjw-style ladder). goodpjw's "LM Ladder v4" now fits a *public-LB model*
  on 44 of their own scored files (ridge on rank differences, LOO error 1.4 pts) and picks mixes that maximise CV +
  forecast public → explicit public-split fitting; their own replay puts the 0.95370 file at CV 0.95204 (vs +72 pts on
  the board). Nothing in the public top is a new feature family. markbarney post-mortem: same picture (orig rows hurt,
  LM seeds level, NNs/TabPFN level, "1 in 10 frauds looks ordinary in every column").
| 11-13 14:35 | harvest 32 (kernels since 11-11 18:40, 17 pulled → `ext/ko32`): dhananjay digit/GLM-boost (8), jamaluddin digit-TE GLM-boost, kava1 catboost v14 ×6, dariushafshar 145-pair stack, goodpjw/alexchilton re-runs | — | 20 new: **−0.000022** → null |
| 11-13 14:42 | harvest 32 datasets (`ext/ds32lm`, `ext/ds32amq`): goodpjw gpt2 seed 2026 (5-fold OOF .95014, test = fold-0 model), compact LM seed 7 (5-fold .94945, maxcorr .972), daoviet GP+DVAE (.94649, maxcorr .982), amanatar rank1-q17 bundle (16 streams, 7 not in pool) | — | gpt2 s2026 +0.000016, lm7 +0.000024, daoviet −0.000019, bundle (incl. megayak) +0.000052 (megayak alone +0.000039) → all null |
| 11-13 14:48 | **conditional independence given y** (`src/cond_indep.py`: LGBM predicts each field from the other 23 inside the 11.7k train positives / 11.7k random negatives, 3-fold; R² or log-loss gain vs marginal; null = same with the field permuted) | null-level in both classes: distance, card_age, customer_age, balance, cvv_retry, time_of_day, day_of_week, prior_disputes, card_type, auth_method, device_type, is_new_merchant, used_vpn (13). Dependent: amount .38/.48, hours .19/.16, txn_count .20/.25, velocity .63/.63, merchant_risk .53/.30, merchant_category .68/.38 (pos/neg), channel, is_foreign, ip_mismatch, billing_mismatch, ai_scam (dependent among positives only) | **13 of 24 fields are independent of everything else given y** → the Bayes log-odds is additive (naive-Bayes) in those 13 and interactions can only live among the other 11. No model in the pool is told this |

**PR-23 (11-13 14:50, before any number): impose the conditional-independence structure.** Block B = the 13 null-level
fields above; R = the other 11. Rationale: the task is positive-limited (Day 9) and every model spends its 9.35k fold
positives on 24-dim structure, including spurious B×anything interactions that the generator does not have. Arms, fold 1,
XGB d3 max_bin 2048 lr .05 GPU (`src/aug_pilot.py`), early stop on the fold (same for all arms → paired read):
**control**; **dup** (each positive +3 exact copies); **aug** (+3 copies with B drawn jointly from a random fold-train
positive = exact draws from P(x|y=1) if the structure holds); **ic** (XGBoost `interaction_constraints` = [R] + each B
field alone: B enters additively, R interacts). Read: solo AUC vs control, and `fold_member_eval.py` delta.
**Bar:** best arm solo ≥ control + 0.0005 → full 5-fold leg + the same structure in the LM (score R with the LM, add
per-value naive-Bayes LLRs for B) and in EBM (pairs restricted to R); pool pass needs fold_member delta ≥ +0.0001.
Honest expectation: shallow trees already find B nearly additive (d2 ≈ d3), so the solo gain is small (+0.0001–0.0003)
and the pool (LM-dominated) absorbs it; the LM version is where the structure could matter (LM fits all 24-field
dependencies from 9.35k positives). Prior 12%.
| 11-13 14:55 | **PR-23 tree arms** (fold 1, XGB d3 max_bin 2048 GPU, seed 0) | control **0.94643**; ic (B only in single-feature trees) **0.94689**; dup×3 0.94626; aug×3 0.94601 | ic **+0.00046**, 0.00004 short of the +0.0005 bar → **FAIL as registered** (bar unmoved). Resampling B *hurts* (aug − dup −0.00025), so augmentation is dead; the additive constraint is the part with signal (dup shows extra positive weight alone costs −0.00017) |

**PR-24 (11-13 14:56, before any number): structural LM = LM over R + naive-Bayes B terms.** Compact label-first LM
(`clm_leg.py --cols R`, distilgpt2, 25% negatives, ep10, lr 2e-4, bs 64, K=4 = arm B's recipe, fold 1) on the 11
dependent fields only; leg = its LLR + Σ_B 1-D LLRs (`src/nb_block.py`, 1-D LightGBM per B field, fold-honest).
Paired reference: PR-18 arm B (compact label-first, all 24 fields, f1 0.94898). Rationale: the LM fits P(x|y) jointly
over 24 fields from 9.35k positives; 13 of them are independent of everything given y, so the joint LM spends capacity
and positives on dependencies that do not exist, and its LLR carries their noise. Rows are also 2× shorter (faster).
**Bar:** solo ≥ arm B + 0.0005 (0.94948), or fold_member_eval delta ≥ +0.0001 → 5-fold leg. Honest expectation:
the LM already learns near-independence; solo ± 0.0003 vs B, absorbed. Prior 12%.
| 11-13 15:10 | PR-23 pool read + EBM arm (fold 1) | `fold_member_eval` ic **−0.000030** (control −0.000056); EBM with the 55 R-pairs only (B additive) **0.94680** vs ebm_i30 0.94688 | ic is absorbed like every tree leg; the structure is worth nothing to EBM (its FAST pair search already avoids B pairs). **PR-23 closed** |
| 11-13 15:10 | naive-Bayes B block (`src/nb_block.py`, 1-D LGBM per B field, fold-honest) | OOF B-term AUC **0.87051** (folds .866-.877); per field: distance .499, card_age .502, time_of_day .497, day_of_week .506, device_type .502 (**no label signal at all**), card_type .511, prior_disputes .525, balance .540, used_vpn .544, is_new_merchant .639, customer_age .649, auth_method .685, cvv_retry .706. Exact-value shrinkage (m=50, `nb_block.py 50`) lowers the sum to .854 | 5 of 24 fields are pure noise (independent of everything, no label signal). Per-value memorisation in B: none (shrinkage only adds variance) |
| 11-13 15:33 | **PR-24 structural LM** (compact label-first distilgpt2 ep10 on the 11 R fields, `--cols`, + Σ_B 1-D NB LLRs; fold 1, K=4) | LM-R alone 0.86893 (fit 33 min, 760 rows/s: 2× arm B's speed); NB-B 0.86587; **LM-R + NB-B 0.94791** (B weight .8/1.2: .94616/.94772) vs arm B (all 24 fields) **0.94898** | −0.0011 solo; fold_member delta **−0.000043**, rho(mega) .968 → **FAIL, PR-24 closed**. The joint LM reads something in the B fields that their 1-D class-conditional marginals do not hold, although LGBM finds no B↔R dependence at the value level (exact-value shrinkage does not hold it either). A free per-column recombination of the ep10 LM (`f1_val_colllr.npy`) is not a fair test: its per-column terms condition on a random-order prefix |
| 11-13 15:37 | LM column-order count vs AUC (goodpjw lm7 fold-0 per-order logliks, 10 orders) | mean of 1/2/4/10 orders: 0.94690/0.94730/0.94746/**0.94761** (logsumexp 10: .94754) | public LM test files use 4 orders vs 10 on OOF → their test columns are ~0.00015 (solo) noisier than the OOF the stacker was fit on; at LM stack shares this is < 0.00005 on test. Finals-time note only |

**PR-25 (11-13 15:39, before the number): LM without the 5 zero-signal fields.** Compact label-first distilgpt2 ep10 (arm-B
recipe, fold 1, K=4) on 19 fields: drop distance, card_age, time_of_day, day_of_week, device_type (1-D AUC .497-.506,
independent of every other field). Paired reference arm B 0.94898. Question: do zero-signal fields only add LLR noise
(their LM terms have sd .01-.16), or does the LM use them as context (PR-24: dropping all 13 B fields from the LM cost
0.0011)? **Bar:** solo ≥ arm B + 0.0005 or fold_member delta ≥ +0.0001. Expectation: ±0.0002. Prior 5%.
| 11-13 15:44 | harvest 33 (kernels since 14:30): denpugovkin scale-aware digit GLM (`ext/ko33`, parquet → `ext/ko33_conv`; fold 5 NaN in the published checkpoint → fold-level read only), giannhs / mathsonchain = submissions only | dgglm parent f1 0.94983, scale_glm 0.94926 | fold_member deltas **+0.000005 / −0.000006**, joint −0.000052 → null |
| 11-13 15:47 | independence at the distribution level (numeric B fields as 10 quantile bins, LGBM multiclass log-loss gain from the other 23 fields; null = field permuted) | positives: distance −.094 (null −.092), card_age −.095 (−.089), customer_age −.095 (−.103), balance −.098 (−.086), time_of_day −.100 (−.101); negatives: within ±.012 of null except customer_age +.022 | no shape/spread dependence in positives either → PR-24's −0.0011 is not explained by B↔R dependence; the joint LM's R part is better when the B tokens are present (training-dynamics/regularisation effect, not structure) |
| 11-13 16:18 | XGB d3 without the 5 zero-signal fields (fold 1, CPU) | control **0.94675** (+0.00032 over all fields 0.94643); + ic 0.94690 | for trees most of ic's gain is "stop splitting on noise fields" |
| 11-13 16:38 | **PR-25 LM without the 5 zero-signal fields** (19 fields, fit 46 min at 534 rows/s) | first **0.94845** vs arm B 0.94898 (−0.0005); fold_member **−0.000064**, rho(mega) .979 | **FAIL**. Opposite of trees: the LM is better *with* the noise fields (their LM terms also help at scoring time: drop5 on the ep10 colllr −0.0003) |

**PR-26 (11-13 16:40, before the number): does the LM gain from extra independent positions?** Arm-B recipe (compact
label-first distilgpt2 ep10, fold 1, K=4) + 5 extra fields = row-shuffled copies of the 5 zero-signal fields (fresh draws,
independent of everything incl. the row's own copies) → 29 fields. If the LM's gain from noise fields is extra
positions/compute or spurious-context evidence, this arm beats arm B; if it is something specific to the real columns, it
loses. **Bar:** solo ≥ arm B + 0.0005 (0.94948) or fold_member ≥ +0.0001 → a "wide" LM axis worth a 5-fold leg.
Expectation: ±0.0003 (most likely slightly worse: more noise LLR terms). Prior 5%.
| 11-13 16:54 | harvest 34: yashteotia "Beginner → Expert" own members (9: logreg, lgb31/4, lgb4 TE/digits/bag, glm/glmboost bags, blend; `ext/ko34_conv`), found via mathsonchain's write-up (their best = mean of Yash's and goodpjw's wide stacks, CV .95262 < pool_v11) | best solo .95110 | **+0.000016** → null |
- Finals arithmetic (for 11-30, from Day 9's measured sampling noise): Kaggle scores the better of two finals, so a hedge
  B adds E[max(0, B − A)] on the private 80%. Best public CV stack (mean −0.00013 vs pool_v11, private-size sd ≈ 0.00012):
  +0.000008; a public ladder file (≈ −0.0005, corr .993, sd ≈ 0.00016): ≈ 0; a near-copy of pool_v11 (sd 3e-5):
  +0.000008. The hedge choice is worth ≤ 1e-5 either way; final #1 by nested CV is what matters.
| 11-13 17:58 | **PR-26 LM + 5 row-shuffled copies of the zero-signal fields** (29 fields, 385 rows/s) | first **0.94748** vs arm B 0.94898 (−0.0015); fold_member **−0.000075** | **FAIL**. Fresh independent fields cost the LM 0.0015 (their LLR terms are pure noise), while removing the *real* zero-signal fields costs 0.0005 (PR-25) → the real fields are not noise to the LM: they carry label signal in the token/string domain (the ep10 LM's distance term AUC .534 vs 1-D numeric .499), invisible to value-level tests. That signal is already in the pool (LMs, digit-TE members). Structure axis (PR-23–26) closed |
- Instrument calibration queued (18:00): arm-B recipe with `--seed 1` (`clm_leg.py --seed`, offsets init, batch order and the
  negative subsample) → seed noise of a fold-1 LM solo AUC, to size today's −0.0005/−0.0011/−0.0015 deltas.
| 11-13 18:02 | fold-honest TE (m=200) of string parts of the "null" fields | distance: value .510, int .506, **frac .523**, last .510; card_age .510; time_of_day .502; balance value .537, **int .556**, frac .508; customer_age .645 | the zero-signal fields' label signal is in their *digits* (distance's decimal part), the digit-key family the public TE members and the LMs already hold. Explains PR-25/26 |
| 11-13 18:05 | PR-23 tree arms, seed 1 (CPU) | control 0.94619, ic **0.94685**, drop5 **0.94676** | replicates seed 0: mean gain ic **+0.00056**, drop5 **+0.00045** → a real solo effect for trees (raw XGB d3) |

**PR-27 (11-13 18:06, before the number): the structure on the strongest tree family (digit-key TE shallow trees).** The
best single in the pool is a digit/per-value TE shallow tree (megayak .95147); our raw-XGB lever was +0.0005 solo. Pilot
`src/dte_pilot.py`, fold 1, XGB d3 max_bin 2048 lr .05: features = raw + fold-safe TE (sklearn TargetEncoder, inner 5-fold,
fold-train only) of every field's exact value and of the 6 floats' digit keys (`ebm_leg.digit_keys` + int/frac parts).
Arms: **A** all features; **B** A without the raw values of the 5 zero-signal fields (their TE/digit columns kept);
**C** B + interaction constraints (R-derived features one group, each B field's features its own group). Reference:
megayak shallow tree fold 1. **Bar:** best arm − A ≥ +0.0004 solo (the raw-XGB effect carries over) **and**
fold_member delta ≥ +0.0001. Honest expectation: TE columns already absorb most noise-field overfitting, gain +0.0002,
pool absorbs (lesson 7: improved legs deliver ~0 to a strong stack). Prior 8%.
| 11-13 18:11 | **PR-27 digit/per-value TE shallow trees ± structure** (`src/dte_pilot.py`, fold 1, 72 fold-safe TE columns, XGB d3 CPU) | A all **0.94948**; B without raw zero-signal fields 0.94947; C + interaction groups 0.94944 (megayak shallow tree fold 1: 0.95038) | **FAIL**: once the TE columns exist the structure adds nothing (the raw-XGB +0.0005 was noise-field overfitting that TE already removes). Structure axis fully closed for trees, EBM and LMs |
| 11-13 19:08 | **instrument calibration**: arm-B recipe (compact label-first distilgpt2 ep10, fold 1) with `--seed 1` | seed 0 **0.94898**, seed 1 **0.94890** (corr .987); 2-seed mean **0.94948** | fold-1 LM seed noise ≈ 0.0001 → PR-24/25/26 deltas (−0.0011/−0.0005/−0.0015) are real. 2-seed mean +0.0005 solo but fold_member −0.000003 (single −0.000017) → seed averaging absorbed, as PR-15 |

### 11-13 hand-off (19:12; harvest re-check pending ~21:00)
- **Best OOF + submitted: pool_v11 0.952705** (unchanged; nothing reached the +0.0001 bar → no submission). Still above
  every public CV-backed stack (mathsonchain's mean of two wide stacks .95262, amanatar .952572). LB top 0.95465 has no
  public notebook; the public band (0.9539) is LB-fitted ladders.
- New measured facts: (1) **13 of 24 fields are independent of all other fields given y** (value and distribution
  level); 5 of them (distance, card_age, time_of_day, day_of_week, device_type) have no value-level label signal, and
  their only signal is in their digits (distance decimal part TE .523). (2) Trees on raw features gain +0.0005 solo from
  dropping those fields or constraining B additive (2 seeds), but nothing once digit/per-value TE columns exist, and the
  pool absorbs both. (3) The joint LM *needs* the B fields: LM-R + naive-Bayes −0.0011, without the 5 fields −0.0005,
  with 5 extra shuffled fields −0.0015 (seed noise 0.0001). (4) LM 2-seed mean +0.0005 solo, pool 0. (5) Public LM test
  files use 4 orders vs 10 on OOF (−0.00015 solo on test).
- Closed today: harvests 32-34 (≈45 new public members incl. 2 new LM seeds, GP+DVAE, digit GLM, Yash's 9), PR-23
  (augmentation / interaction constraints / R-pair EBM), PR-24 (structural LM), PR-25, PR-26, PR-27 (structure on TE trees).
- Tooling: `src/cond_indep.py`, `src/aug_pilot.py` (arms control/dup/aug/ic, `--drop`), `src/nb_block.py`,
  `src/dte_pilot.py` (72 fold-safe TE columns), `clm_leg.py --cols/--pad_shuffle/--seed`, `ebm_leg.py --rpairs`.
- Untested classes that remain: none cheap. Keep harvesting every few hours (Sameer's "every bank found" re-run was still
  RUNNING at 19:10 → `kaggle kernels output sameershaikh27/s6e11-fraud-wide-pooled-stack-every-bank-found`).
  Finals (11-30): final #1 = best nested-CV pool; the hedge choice is worth ≤ 1e-5 (arithmetic above).

**PR-28 (11-13 19:14, before the number): fresh negative subsample every epoch** (`clm_leg.py --neg_resample`). Arm B
fits one fixed 25% negative subsample 10 times; this draws a new 25% each epoch (same steps and compute), so the fit
sees ~94% of the fold's negatives. XGB gained ≤ +0.0006 from 4× negatives (Day 9). Reference: arm B seeds 0/1 mean
0.94894 (seed noise ≈ 0.0001). **Bar:** solo ≥ 0.94944 (+0.0005) or fold_member ≥ +0.0001. Expectation: +0.0002 solo,
absorbed. Prior 5%.

## Day 11 (2026-11-16)
- Session 08:05 → 22:00. PC had rebooted (uptime 4 min at 08:08) → PR-28 died after epoch 2; resumed from its
  checkpoint 08:40 (`logs/pr28_f1_resume.log`, `--tag _first_ep10_rs`). No sudo → GPU power cap not available.
- LB top **0.95931** (Smart Manoj), 0.95725 (Dharun MK), 0.95568, 0.95499; best public notebooks 0.95421-0.95423
  (goodpjw LM Ladder, areebbb, asteriospanoras "This Score Is Not Real", malyshev = 0.8/0.2 rank mix of the two).
  The +0.005 jumps of the top two have no notebook and are far beyond any CV-backed file (best public nested CV
  .95260) → LB probing / public-split fitting; does not concern the private 80%. Ignore.
| 11-16 08:30 | harvest 36 (14 kernels since 11-13: azizdzhon BPE-token TE LGB .95052, zohrab GLM-offset artifacts (all = goodpjw copies already pooled), yekenot RealMLP v3 .95019, kiza digit trees/catboost/resnet, liamob96 hill climb, dhananjay part 3 wide stack/mix, naumov xgb2_12, sameershaikh "every bank found" wide stack (nested .95256); `ext/ko36`, `ext/ko36_conv` via scratch conv) | — | `pool_add_dir` on v7: ko36 5 new **+0.000017**, ko36_conv 4 new **+0.000027** (megayak alone +0.000039) → null. Every public wide stack (.95256-.95260) still < pool_v11 |
| 11-16 08:50 | ep10 LM per-column LLR terms (24, standardized) as stacker columns vs their sum, fold 1 inside v7+megayak member matrix | sum −0.000336, cols −0.000286, cols+sum −0.000361 | cols − sum +0.00005 → null (the re-weighting of per-column terms carries nothing) |

**PR-29 (11-16 09:05, before the number): 5-fold compact label-first LM leg** (PR-18 arm B recipe: `clm_leg.py --label
first`, distilgpt2, 25% negatives, ep10, lr 2e-4, bs 64, K=4 val and test; Kaggle `s6e11-clm-5fold`, GPU0 folds 1-3, GPU1
folds 4-5). Our best own fold-1 LM (0.94898, +0.0005 solo over `_lm_distilgpt2_ep10`), never built as a full leg.
**Bar:** pool_v11 + this leg ≥ pool_v11 + 0.0001 (2.5 sd) → submit. Honest expectation: fold-1 fold_member −0.000024 →
+0.00000…+0.00004 at pool level (absorbed). Runs on otherwise idle Kaggle quota. Prior 7%.
| 11-16 09:24 | **PR-28 fresh negative subsample every epoch** (resumed after the reboot from the epoch-2 checkpoint) | first **0.94860** vs arm B seeds 0.94898/0.94890 | fold_member **−0.000041** (arm B −0.000017) → **FAIL**. Seeing ~94% of the negatives instead of one fixed 25% does not help the LM (consistent with PR-15 / the all-negatives PR: the LM is positive-limited, not negative-limited) |
| 11-16 09:10 | harvest 37 datasets (alexchilton oof-predictions 11-15 update, goodpjw gpt2 s2026 with a **5-fold test file**) | — | 1 new member +0.000010 → null. gpt2s2026 (pool_v13 weight .182) previously had a fold-0-only test file; replaced `ext/ds32lm/gpt2s2026/test.npy` by the 5-fold mean (Spearman .9977 to the old; old kept in `ext/ds32lm_old/`) → better test side for any pool that holds it |
| 11-16 09:34 | **pool_v13b** = pool_v13 sources with gpt2s2026's 5-fold test file | OOF **0.952713** (= v13; +0.000008 vs v11) | test Spearman v13b/v13 .99996, v13b/v11 .99965. Finals candidate #1 (same OOF tier as v11, better test side for its 3rd-largest member); not submitted (< +0.0001 bar) |

**PR-30 (11-16 09:50, before the number): original rows inside the LM fit** (`clm_leg.py --orig_pos_rep 4`): arm-B recipe
(compact label-first distilgpt2 ep10, fold 1, K=4) + the 20k original rows with their own labels (negatives at the same
25%, the 339 positives ×4 ≈ +1.4k positive rows, +15% positives). Rationale: the task is positive-limited (−0.0013 per
halving for the LM) and the original positives are the rows the generator's P(x|y=1) was fit on. Against: orig rows hurt
XGB (−0.00014, Day 1) and orig-only replicas cap at .925 (the generator's samples differ from its training rows); orig
pre-fit of the LM was noise (Day 2). **Bar:** solo ≥ 0.94944 (arm B seeds mean + 0.0005) or fold_member ≥ +0.0001.
Expectation: −0.0003…+0.0002. Prior 4%.
| 11-16 10:47 | **PR-30 original rows in the LM fit** (+6,372 orig rows: 25% of orig negatives, 339 positives ×4) | first **0.94584** vs arm B 0.94898 (−0.0031) | fold_member −0.000037, rho(mega) .967 → **FAIL**. The original rows are a different distribution from the generator's samples (as for trees, −0.00014, but 20× worse for the LM): mixing them in corrupts P(x|y=1). Orig data closed for every model family here |
| 11-16 12:10 | harvest 38 (kernels since 08:00: kiza TabM .94629 (maxcorr .975, first TabM), shivam GLM-boost .94708 / LGB-FE .94567 (submission → `ext/ko38_conv`), alexchilton re-run; datasets: alexchilton oof-predictions 09:40 update → `ext/ds38/aco`) | — | 5 new: **−0.000006** → null. LB top unchanged (0.95931 / 0.95725 / 0.95568) |
| 11-16 14:40 | harvest 39 (kernels since 12:00: shivam xgb-GLM-boost .94739 → `ext/ko39_conv`; dual-GLM blend, bhuvannr/asteriospanoras/malyshev = LB-steered blends/pinned public files, no OOF) | — | **−0.000006** → null |

### 11-16 afternoon — exploration reset (user: "no progress for days = too much exploitation")
- Checked the "LB top is probing" assumption instead of inheriting it (lesson 11): full public LB download → Smart Manoj
  0.95931 = **150 submissions**, 강북구집돌이 0.95568 = 142, Dharun 0.95725 = 54 (ours 14). On ~60k public rows (~1k
  positives) lifting one hidden positive from the median to the top is worth ~0.0005 AUC, so 10-20 probed positives = +0.005
  → consistent with row-group probing; nothing transfers to private.
| 11-16 15:00 | test-side leak/structure checks (`scratch leak_checks.py`) | test ids = contiguous block 699960-999943 after train; label autocorr in combined id order lag 1-3 ±0.0009; test pool-score lag-1 autocorr −0.0035; Hamming ≤ 2 duplicates (rows sharing ≥ 22 of 24 fields) over all 276 column pairs, train+test: **0** | no leak, no ordering, no near-duplicate structure → the LB jumps are probing |

**SIM-1 (11-16 15:10, instrument, before any number): how far is the pool from the Bayes ceiling?** All levers since Day 4 were
judged against each other; none against the ceiling, so "flat" never said whether headroom exists. `src/sim_ceiling.py`
samples a 700k-row synthetic competition (prior 1.67%) from a *known* generator = our compact label-first LM (fold-1 seed-1
model, real-data f1 0.94890), label first, fields in a fixed order, T=1 → exact Bayes log-odds per row. Students on the same
5-fold split (`S6E11_DATA=sim`): (a) the compact LM recipe itself (arm B: 9.35k positives, ep10), (b) XGB d3 raw, (c) digit-TE
trees (`dte_pilot.py`). Read on fold 1: Bayes AUC − student AUC (paired, same rows). Interpretation: gap ≤ 0.0005 for the
best student → the real pool (0.9527) is plausibly at its ceiling and the private LB is decided by noise; gap ≥ 0.002 →
real headroom, located in whichever student closes least (estimation from few positives vs model class). Caveat: the
student LM is well-specified for this generator (favourable), and the real generator is not our LM.
| 11-16 16:30 | **PR-29 5-fold compact label-first LM leg** (Kaggle 2×T4, 5.3 h; `ext/own_clm5f`) | OOF **0.94964** (folds .94865/.94916/.95550/.95033/.94530; best own LM, > ep10 .94987? no: ≈ ep10, < megayak .95043) | v7 + megayak + clm5f **+0.000045** vs megayak alone +0.000039 → **+0.000006 → FAIL**. As predicted from the fold-1 read; the compact format is megayak's kind |
| 11-16 16:15 | **SIM-1 data**: 700k rows sampled from the seed-1 compact LM (T=1, fixed order; 899 malformed rows rejected, as GReaT does) → `data/sim`, exact Bayes `results/sim_bayes.npy` | Bayes AUC **0.95240** (folds .95298/.95295/.95097/.95286/.95222) | the synthetic world sits at almost exactly the real pool's level (0.9527) |
| 11-16 16:17 | SIM-1 student: digit/per-value TE XGB d3 (`dte_pilot.py` arm A, fold 1) | sim **0.94771** vs Bayes 0.95298 → gap **0.0053** (real data same model 0.94948) | trees leave 0.005 on the table in a world whose generator is an LM. LM student pending |
| 11-16 16:25 | harvest 40 (kiza slim, evgendvorkin EDA, longnguyen xgb, goodpjw ladder-meets-stack) | — | no OOF files → nothing to add |
| 11-16 17:21 | **SIM-1 LM student** (arm-B recipe = the generator's own recipe, 9.35k positives, fold 1) | Bayes **0.95298** / LM student **0.94827** (−0.0047) / digit-TE trees 0.94771 (−0.0053) / nested stack LM+trees **0.94943** (−0.0036); rank corr(Bayes, LM) .970 | **The plateau is estimation error, not a ceiling**: even a perfectly specified student misses the Bayes AUC by 0.0047 at this many positives, and the students' sim AUCs match their real fold-1 counterparts (LM .9489, trees .9495). If the real world is alike, the real pool (f1 .9515) sits ~0.002-0.003 below its ceiling. Caveat: the real generator learned P(x|1) from 339 orig positives → likely simpler than this one (fit to 9.35k) → real gap may be smaller |

**SIM-2 (11-16 17:25, instrument): variance vs bias of the gap.** In the sim world: LM student seed 2 (`--seed 1`) and
2-seed average; + XGB raw / EBM students; nested-LR "sim pool" over all students. Read: how much of the 0.0047 gap seed
averaging and stacking close. If a sim pool of ~4 students closes to ≤ 0.001, the real pool is likely at its ceiling;
if the gap stays ≥ 0.002 after averaging, the residual is bias → levers must change the inductive bias (e.g. priors that
share strength between the y=0 and y=1 conditionals), not add members.
| 11-16 18:30 | **SIM-2 variance vs bias** (sim fold 1; Bayes 0.95298) | LM seed 0 .94827 / seed 1 .94853 (corr .984) / **2-seed avg .94907** (+0.0007); XGB d2 raw .94534; digit-TE trees .94771; nested stack (2 LMs + TE + XGB) **.94973** (−0.0033); Bayes added to that stack .95286 (the students add nothing to the truth) | Seed averaging and stacking close only ~0.0015 of the 0.0047 gap; the rest is **shared estimation error**: every student sees the same 9.35k positives and makes the same mistakes (seed corr .984 ≫ corr with Bayes .970). That part is not reducible by adding members, seeds, model classes or stackers on the same rows, which is exactly the 10-day null pattern. Reading for the real pool: it sits at the data-limited frontier (≈ Bayes − 0.003 in an LM-generated world); the honest-CV plateau (.9526-.9527 for us and every public CV-backed stack) is that frontier, and the private LB among honest teams will be decided by noise-level edges |

**SIM-3 (11-16 18:40, before the number): do unlabeled rows reduce the shared estimation error in the sim world?** PR-19's
recipe (`clm_leg.py --label any --unlab_val`: the 140k fold-1 val rows label-free in a label-anywhere fit) on `data/sim`.
Reference: sim label-first students .94827/.94853 (seed sd ~.0002; real PR-18: label-any first-read ≈ label-first).
Unlabeled rows are the only extra *information* available; if they do not help where the generator is exactly an LM of
this kind, semi-supervision is closed for good; if they help (≥ +0.0005 first read), PR-19's real-data failure was
specific and worth a re-run with test rows. Prior 15%.
| 11-16 19:50 | harvest 41: dariushafshar GPU members (`ext/ds41/gpu`: digit-token transformer .94419 **maxcorr .909** = most decorrelated member seen, scratch target-first digit LM .94549, CatBoost exact-value cats .94659); kernels since 16:20 = no new OOF (sameershaikh csv stacks, parth catboost, ladders) | — | + megayak **+0.000004** vs megayak alone +0.000039 → null. Even a .909-correlated member adds nothing: consistent with SIM-2 (the pool's remaining error is shared by every estimator trained on these positives) |
| 11-16 20:30 | **SIM-3 unlabeled rows in the sim world** (label-anywhere + 140k fold-1 val rows label-free, `data/sim`) | first read **0.94857** vs sim label-first students .94827/.94853 | **FAIL** (+0.0001 ≤ seed noise, bar +0.0005). Even where the generator *is* an LM of this kind, label-free density of extra rows does not reduce the shared estimation error → semi-supervision closed for good (with PR-19 and the 11-04 EM) |

### 11-16 hand-off (20:40)
- **Best OOF: pool_v13b 0.952713** (= v13 with gpt2s2026's 5-fold test file; finals candidate #1); submitted best pool_v11
  0.952705. Nothing reached the +0.0001 bar → no submission today.
- Closed today: PR-28 (fresh negatives per epoch), PR-29 (5-fold compact LM leg, +0.000006), PR-30 (orig rows in the LM,
  −0.003 solo), per-column LLR stacker columns, harvests 36-41 (~45 public members incl. TabM, BPE-token TE, a .909-correlated
  digit transformer), test-side leak checks (none), LB-top probing (verified: 150/142 submissions).
- **New instrument and the day's finding (SIM-1/2/3, `src/sim_ceiling.py`, `data/sim`, `results/sim_bayes.npy`)**: in a
  world generated by our own LM, exact Bayes .953, a perfectly specified student .948, seeds+classes+stack .9497. The
  remaining ~0.003 is estimation error shared by every estimator trained on the same 9.35k positives; members, seeds,
  stackers and unlabeled rows do not reduce it. This explains the 10-day null pattern: the pool (and every honest public
  stack, .9526-.9527) sits at the data-limited frontier.
- What could still move it: *information*, i.e. a prior that matches the generator. The real generator learned P(x|1) from
  339 orig positives, so its LLR is a low-complexity function around those rows. Candidates for the next session:
  (1) SIM-4: build the sim world from a GReaT replica trained on orig (`great_e40.pt`, real-generator-like) and measure the
  student gap there (tells whether the real gap is smaller than SIM-1's); (2) replica-initialised LM as a full 5-fold leg
  (PR-1 arm 5 was +0.00055 solo from the prior; fold-1 pool read −0.00008 was 1 run) priced in the full pool;
  (3) keep harvesting. Finals (11-30): final #1 = best nested-CV pool (v13b/v11); hedge worth ≤ 1e-5.
| 11-16 20:55 | SIM-3 other reads (sim, label-any + unlabeled) | last .94550, any .94839 | no read gains; closed |
| 11-16 21:10 | harvest 42: shivam GLM digit-TE LGB3 .95014 / XGB .95049 (`ext/ko42_conv`); amanatar sovereign vault 11-16 (`ext/ds42_conv`: P1-P6 incl. deep neural GAM .95150, cv_fortress stack .95256) | — | ko42 −0.000004; vault + megayak +0.000029 (megayak alone +0.000039) → null. Session end 21:15 |

**SIM-4 (11-16 21:10, instrument, registered before any number): a replica-generated world.** SIM-1's generator was fit
on 9.35k synthetic positives; the real generator learned P(x|1) from the 339 original positives, i.e. a lower-complexity
LLR. Step 1 (tonight): compact label-first replica fit on the 20k original rows only (`clm_leg.py --orig_only --epochs 30`,
fold-1 real read = its fidelity, expected ~.92 like the GReaT replicas). Step 2 (next session): sample 700k rows from it
with `sim_ceiling.py --model_pt results/_clm_orig_e30_first/f1_model.pt`, train the same students, read Bayes − students.
If the gap there is ≤ 0.001, the real pool is at its ceiling; if it stays ~0.003-0.005, the shared-error picture holds for a
real-generator-like world.
| 11-16 21:25 | **pool_v13b submitted** (user asked; best OOF 0.952713). Finals candidates on the board: pool_v13b (#1 by CV), pool_v11 (0.952705) |
| 11-16 21:37 | **SIM-4 step 1**: compact label-first replica on the 20k orig rows only (30 ep) | real fold-1 AUC **0.90445** (GReaT replicas .920-.928) | usable as a "339-positive" generator. Step 2 started 21:40: 700k rows → `data/sim4`, Bayes → `results/sim4_bayes.npy` (`logs/sim4_gen.log`, ~55 min; then drop malformed rows as for SIM-1 and run `S6E11_DATA=sim4` students: `clm_leg.py --tag _sim4_first_ep10`, `dte_pilot.py --arms A`, `sim_students.py 1`) |
| 11-16 23:10 | SIM-4 step 2: `data/sim4` ready (699,099 rows after dropping 861 malformed; Bayes AUC 0.93226, folds .93572/.93112/.92857/.93170/.93375) | — | students started 23:05 and **stopped by the user at 23:10** before any number. **RESUME:** `S6E11_DATA=sim4 ~/venvs/lm/bin/python src/clm_leg.py --folds 1 --label first --model distilgpt2 --epochs 10 --tag _sim4_first_ep10 --no_test` (~75 min) and `S6E11_DATA=sim4 NTHREAD=4 python src/dte_pilot.py --fold 1 --arms A` (~10 min), then compare against `results/sim4_bayes.npy` on fold 1 (same snippet as SIM-2) |

## Day 12 (2026-11-17)
- Session 09:38 → 22:00. PC had rebooted again (uptime 1 h at 09:38). LB top 0.95960 / 0.95837 (probers, as on 11-16).
| 11-17 09:50 | SIM-4 student: digit-TE XGB d3 (`dte_pilot.py` arm A) on `data/sim4`, fold 1 | sim4 **0.92472** vs Bayes f1 **0.93572** → gap **0.0110** (SIM-1 world: 0.0053) | trees sit twice as far from Bayes in the replica world. LM student running (`logs/sim4_lm_f1.log`) |

**SIM-5 (11-17 10:00, registered before any number): does a generator-matched prior close the shared estimation error?**
In the sim4 world the true generator is a compact LM fit on the 20k orig rows. Student arms (fold 1, arm-B recipe, ep10):
(a) default init (= SIM-4 student, running); (b) init from an independent orig-only replica (`--orig_only --seed 1`, same
recipe as the generator, different seed) → `--init_pt`. (b) is the most favourable form of the "replica-init" lever
(PR-1 / hand-off item 2): the prior matches the generator in kind, format and data. **Bar:** (b) − (a) ≥ +0.001 on fold 1 →
the real 5-fold replica-init leg (Kaggle) is worth building and pricing in the pool; < +0.0005 → replica-init closed (the
real replica .904 is a far weaker match than this one). Prior 20%.
| 11-17 10:30 | harvest 43 (14 kernels since 11-16 21:00 + 2 datasets): shivam triple-GLM joint-TE cb/lgb/xgb (.9502-.9506, `ext/ko43_conv/sh3_*`), yekenot RealMLP 11-17 re-run .95031 (`yk_rmlp17`), naumov XGB2_12 (duplicate), alexchilton 13 OOF without test files, sriram/malyshev datasets = test-only LB blends | — | 4 new: **−0.000012** → null |
| 11-17 10:50 | **SIM-4 students** (replica world: generator = compact LM fit on the 20k orig rows; fold 1, Bayes **0.93572**) | LM arm-B student **0.92499** (gap 0.0107, rho(Bayes) .935) / digit-TE trees .92472 (0.0110) / XGB d2 raw .92184 (0.0139) / nested stack of the three **0.92807 (gap 0.0077)** | In a world whose generator learned P(x\|1) from 339 positives, the students sit **2× further** from Bayes than in SIM-1 (stack gap 0.0033 there). The "lower-complexity real generator → smaller gap" hope is wrong in this world: the gap grows. If the real world is alike, the real pool may sit well below its ceiling, and the information that can close it is the generator's prior → SIM-5 decides whether a replica prior recovers it |
| 11-17 11:25 | SIM-5 step 1: independent orig-only replica (same recipe as the sim4 generator, `--seed 1`) read directly on sim4 fold 1 | **0.89231** (Bayes .93572, rho(Bayes) **.777**); stacked with the LM student .92571 (student alone .92499) | Same data, same recipe, another seed → a very different generator: most of the sim4 Bayes LLR is **seed-specific idiosyncrasy of the generator's fit**, learnable only from its samples. Expect replica priors (SIM-5 step 2) to help little; mirrors the real replica (.904) |
| 11-17 12:32 | **SIM-5 step 2: replica-initialised student** (init = the independent orig-only replica, then arm-B ep10 on sim4 train, fold 1) | **0.92301** vs default-init student 0.92499 (**−0.0020**); rho(Bayes) .920 vs .935; 4-student nested stack .92814 (3 students .92807) | **FAIL** (bar +0.001). Even where the prior matches the generator in kind, format, data and recipe, starting from it hurts: the generator's LLR is dominated by its own seed-specific fit (step 1: rho .78), and a replica's idiosyncrasies are a wrong prior that 10 epochs do not fully unlearn. **Replica-init closed for good** (with PR-1 on real data); hand-off item (2) dropped |
| 11-17 14:55 | harvest 44 (kernels since 08:00: busyaprime "124 voices", aikoog, sameershaikh re-runs, kospintr, cartoonistbeard, mzishran, modansaif, scchuy additive digit trees — no OOF files; alexchilton oof-predictions 09:15 update → `ext/ds44/aco`) | — | 3 new **+0.000009** → null |
| 11-17 16:45 | harvest 45 (goodpjw board model + RealMLP, kagankoral final-pick check, muhakabartay FinTFM, mathsonchain, evgendvorkin re-run; asteriospanoras board files = test-only) | — | no new OOF files → null. LB top unchanged (0.95960 / 0.95837 / 0.95648, probers) |
- Magnitude gate (no run): EM / pseudo-labels on the ~5k unlabeled test positives. Upper bound = perfectly labelled +50%
  positives ≈ +0.0008 solo LM (−0.0013 per halving), less in the pool; EM recovers a fraction and SIM-3 found label-free
  rows worth 0 even in an LM world → < +0.0002 pool at best, under the bar → not run.
| 11-17 18:40 | harvest 46 (amanatar "frontier & dual shield" = test-only submissions; no other new kernels/datasets with OOF) | — | null |
- 11-17 18:45 user: "harvesting keeps us behind by construction — try own ideas". Harvesting stops being the default activity.
| 11-17 18:55 | **pool residual scans** (pool_v13b OOF, Platt-recalibrated; excess positives / sqrt(sum p(1-p)) per cell) | 1-D: 24 fields × ≤20 bins, max \|z\| **2.26**; 2-D: all 276 field pairs × 8×8 bins = 8,980 cells, max \|z\| **3.67** (null max ≈ 3.9) | the pool is calibrated in every marginal and pairwise segment: no coarse blind spot exists; the residual is row-level (estimation error), as the SIMs say |

**S12-1 (11-17 18:50, before the number): LM across-order spread.** Fold-1 arm-B LM (seed 1) scored under 8 separate column
orders (`src/lm_orders.py`). If the per-row sd of the 8 LLRs (LM uncertainty) carries signal the pool lacks, fold_member
(+ sd, + mean×sd) ≥ +0.0001. Prior 5%.

**S12-2 (11-17 19:00, before the number): self-training on the test rows (hard EM, one step).** Teacher = the fold-1 arm-B LM
(seed 1, trained without fold 1) scores the 300k test rows (K=2); log-odds shifted to the train prevalence (no val labels);
labels drawn once; positives + 25% of negatives (~5k + ~74k rows) added to the fold-1 fit of the arm-B recipe (seed 0, same
train subsample as `_clm_first_ep10_first` .94898 → paired). Rationale: unlabeled test rows are the only new samples of the
generator; for a generative model EM can use them (SIM-3's label-free variant could not). **Bar:** solo ≥ .94898 + 0.0005 or
fold_member ≥ +0.0001. Expectation 0…+0.0003 solo. Prior 7%.
| 11-17 20:28 | **S12-1 LM across-order spread** (fold 1, seed-1 arm-B LM, 8 separate orders) | per-order solo .94778-.94871, mean .94894; per-row sd alone AUC **0.558** (corr with mean −0.09) | fold_member: mean −0.000064, sd −0.000032, mean×sd −0.000080, joint −0.000071 → **FAIL**. The LM's order disagreement is a weak fraud signal (sd > 0 on suspicious rows) that the pool already holds |

### 11-17 hand-off (20:35)
- No new best; pool_v13b 0.952713 (submitted 11-16) stays finals #1. Closed today: SIM-4 (replica world gap 0.0077 stacked),
  SIM-5 replica-init (−0.002 even in the replica world; independent replica rho(Bayes) .78 → generator LLR is mostly
  seed-specific), S12-1 order spread, residual scans (no 1-D/2-D blind spot), harvests 43-46 (null).
- **In flight at session end: S12-2 self-training** (teacher `results/_lmord_f1_test.npy` = seed-1 LM on test, K=2; student
  `logs/s122_student.log` → `results/_clm_s122_pseudo_first/f1_val.npy`, ~22:30). **RESUME:** compare with
  `_clm_first_ep10_first` (.94898, same seed and train subsample) and run
  `python src/fold_member_eval.py _clm_s122_pseudo_first _clm_first_ep10_first`. Bar in the S12-2 registration.
  If it passes: a second EM step (student as teacher) and the co-training variant (views R / B are conditionally
  independent given y, `src/cond_indep.py` → textbook co-training conditions).
- User direction (11-17 18:45): stop leading with harvests; generate and test own ideas.
| 11-17 20:46 | **S12-2b companion: XGB d2 raw + the same pseudo-labelled test rows** (all 300k, teacher = fold-1 LM, labels drawn once; paired, fold 1) | base .94662 / + pseudo rows **.94665** (+0.00003) | fold_member base 0.000000, pseudo **−0.000019** → FAIL: the LM's knowledge does not reach the trees through unlabeled test rows in any form the pool lacks |
- **Own-idea queue for next session** (none run yet; register each before running):
  1. S12-2 follow-ups if it passes: second EM step (student → teacher), soft labels re-drawn every epoch, then a 5-fold leg.
  2. Co-training over the two conditionally independent views (R = 11 dependent fields, B = 13 independent ones,
     `src/cond_indep.py`): each view's model labels test rows for the other (the textbook case where unlabeled data helps).
  3. Sim-world recipe search with a low-noise metric: in `data/sim` (Bayes known) rank LM-student variants by
     corr(student LLR, Bayes LLR) over all 140k val rows instead of AUC on ~2.3k positives (dropout, weight decay,
     epochs 6-14, neg_frac, model width); port only variants that move that metric to real data.
  4. Tokenisation marginalisation: the generator sampled BPE pieces freely, so a numeric string can come from several
     tokenisations; score log P(x|y) as a logsumexp over the 2-3 most likely tokenisations of each numeric value.
  5. 10-fold LM leg: each model sees 90% of the positives (+12.5%; −0.0013 per halving ⇒ ~+0.0002 solo on the test side).
| 11-17 21:58 | S12-2 student **killed by the user at step 32000/35420** (90%), before scoring | — | no read. A checkpoint `results/_clm_s122_pseudo_first/f1_ckpt.pt` may allow a resume: re-run the same `clm_leg.py ... --pseudo_test results/_lmord_f1_test.npy --tag _s122_pseudo` command (same seed → same pseudo labels) |

## Day 13 (2026-11-18)
- Session 08:20 → 22:00. PC had rebooted again (uptime 4 min at 08:21). S12-2 student resumed from its epoch-9
  checkpoint (`logs/s122_student_resume.log`).
- **SIM instrument calibration** (no new run; sim fold 1, 139.8k val rows): corr(student LLR, Bayes LLR) seed 0 **.97192**,
  seed 1 **.97239**, 2-seed avg **.97606** (AUC .94827/.94853/.94907). Residual var after a linear fit to Bayes: .2866 /
  .2851, of which **.2028 is shared between seeds (71%)**; row-bootstrap sd of a paired corr difference **.00012**, seed
  spread ≈ .0005. The corr metric separates seeds by sign where AUC on ~2.3k positives cannot (e.g. the SIM-3 anyU student:
  AUC .94857 > both seeds but corr .97069 < both).

**SIM-6 (11-18 08:20, registered before any number): LM recipe search in the sim world on the low-noise metric.** Every LM
recipe choice here (ep10, lr 2e-4, dropout 0.1, wd 0, 25% negatives, equal row weights) was picked on fold-1 AUC (seed noise
~1e-4, gaps of interest ~1e-4) or copied. In `data/sim` the Bayes LLR is known, so a variant can be ranked by corr(student,
Bayes) over all 140k val rows. Arms (arm-B recipe + one change each, fold 1, `S6E11_DATA=sim`, `--no_test`; new
`clm_leg.py` flags `--wd --dropout --ema --pos_w`): wd 0.1; dropout 0.2; dropout 0.0; EMA 0.9998; pos_w 3; epochs 6;
epochs 14; lr 1e-4; neg_frac 0.5. Read per arm: corr, AUC, and the residual covariance shared with seed 0 (a variant that
only lowers its own variance is what the pool already gets from averaging; the pool can use only a lower *shared* part).
**Bar:** corr ≥ .97215 (seed mean) + .0015 (≈ 5 seed-sd) **and** shared cov ≤ .2028 − .01 → port the arm to real data
(fold-1 arm-B variant, `fold_member_eval.py` ≥ +0.0001 → 5-fold leg on Kaggle). Expectation: most arms within ±.001;
EMA / dropout move corr through variance only (shared cov unchanged); pos_w and wd are the ones that could change the
bias. Prior 15% that any arm clears both parts.
| 11-18 08:35 | screen: does the shared sim error depend on value rarity? (sim, 2-seed avg student; per-row log counts of each field's value in train / in train positives) | resid corr with mean log-count −.078, #fields with ≤2 positive occurrences +.078; a Bayes-supervised correction s + F + s·F (half-split) lifts corr .97604 → .97670, AUC +0.0003 | real-data port (pool_v13b OOF + label-free counts + fold-honest positive counts, LR 5-fold): base .952702, +F .952681, +F+pF **.952538** → **null**. Supervised by labels instead of the Bayes LLR, the rarity correction is all variance |
| 11-18 08:44 | **S12-2 self-training on test rows** (resumed from the epoch-9 checkpoint; +79k pseudo-labelled test rows, 4,978 drawn positives) | first **0.94847** vs paired arm B 0.94898 (−0.0005) | fold_member **−0.000040** (arm B −0.000017) → **FAIL**. Teacher-drawn labels on test rows add the teacher's errors as data; hard EM is closed with SIM-3 / PR-19 / the 11-04 soft EM. Queue item 1 (EM follow-ups) dropped |
| 11-18 08:50 | sim error structure across student families (fold 1, error in Bayes units after a linear fit) | resid sd LM .549/.544, digit-TE trees .665, XGB raw .760; error corr LM–LM **.71**, LM–trees **.42/.32**, trees–trees .75. Stack weights fit to the **Bayes LLR** (oracle) AUC .94976 vs label-fit LR .94967 (same weights ≈ .35/.35/.17/.14) | the label-supervised LR stacker is already oracle-efficient: the whole stack gap (0.0032) is member error, none is combiner error. Cross-family errors are only weakly shared → a stronger non-LM member (error sd ≲ .6 at corr ≤ .45 with the LM) is what would close the sim gap; same-family LM variants must lower the *shared* part (SIM-6) |
| 11-18 08:55 | `src/sim_rank.py` (SIM-6 read; errors in Bayes-LLR units) on the existing SIM-3 student | label-any + unlabeled-val student: corr .97074 (< seeds .97192/.97239) but shared error cov with seed 0 **.186** vs seed-to-seed **.212**; avg(it, seed 1) corr **.97706** > avg(seed 0, seed 1) .97606 | in the sim, a *different recipe* of the same family already lowers the shared part (diversity), which the real pool gets from its many LM recipes (masa GReaT, megayak compact, gpt2s2026, ours) — consistent with PR-19's real −0.0001. So SIM-6's corr part (+.0015) is the binding half of its bar |
| 11-18 09:55 | **SIM-6 wave 1** (sim fold 1; ref seeds corr .97192/.97239, avg .97606; shared cov seed-seed .2117) | EMA 0.9998 **.97565** (AUC .94918; cov with seed 1 .2041); wd 0.1 .97099; pos_w 3 .94579 | wd and pos_w FAIL (pos_w distorts the fit badly). **EMA passes the corr half (+.0035 ≈ a 2-seed average from one run) but not the shared half** (−.008 vs −.01 bar): a variance reducer, as expected. Wave 2 (Kaggle `s6e11-sim6-c`): EMA 0.99995 over 14 epochs; gpt2-124M student |
| 11-18 09:59 | **SIM-6 dropout arms** (Kaggle sim6-b) | dropout 0.2 **corr .97570, AUC .95001**, shared cov with seed 0/1 **.194/.188** (seed-seed .212), avg with seed 1 .97809; dropout 0.0 **.92609** (AUC .94147) | **dropout 0.2 PASSES both halves of the SIM-6 bar** (+.0036 corr, −.018/−.024 shared): regularisation strength moves the student toward Bayes *and* off the seeds' shared error; no dropout is catastrophic (−.046). Port registered below |

**PR-31 (11-18 10:00, before the number): real-data port of SIM-6's dropout.** Arm-B recipe (compact label-first distilgpt2 ep10,
lr 2e-4, bs 64, 25% neg, K=4, fold 1, seed 0 → paired with `_clm_first_ep10_first` .94898) with `--dropout 0.2` and `--dropout
0.3` (Kaggle `s6e11-pr31`). **Bar:** solo ≥ .94948 (+0.0005) **or** fold_member ≥ +0.0001 → 5-fold leg (+ test) on Kaggle,
priced in the full pool (submit at ≥ +0.0001 over pool_v13b). Expectation from the sim: solo +0.001…+0.0016; pool part
uncertain (masa/megayak/gpt2s2026 are dropout-0.1 fits whose shared error a dropout-0.2 LM partly escapes). Prior 30%.
| 11-18 10:42 | SIM-6 epochs 6 (local) | corr **.97489**, AUC .94952, shared cov .211/.196 | +.0027 corr: in the sim world the ep10 recipe overfits (regularisation direction consistent with dropout 0.2). Caveat: on real data ep10 beat ep5 (short format, 11-03) → PR-31 decides whether the sim's direction transfers |
| 11-18 11:50 | **PR-31 real port of dropout** (Kaggle, fold 1, arm-B recipe, seed 0) | dropout 0.2 **0.94823** / 0.3 **0.94818** vs arm B (0.1) 0.94898 | fold_member −0.000013 / −0.000059 (arm B −0.000017) → **FAIL**. The sim's direction (more regularisation → closer to Bayes) **reverses on real data**: the SIM-1 generator (a student-recipe LM fit on 147k rows) is smoother than the real one (GReaT fit on 20k orig rows; SIM-5: seed-specific idiosyncrasy), so SIM-1 is not a valid lab for recipe search. Remaining local sim arms (dropout .4, dropout .2 + EMA) cancelled |

**SIM-7 (11-18 11:55, before any number): is the SIM-4 world a valid recipe lab?** SIM-4's generator was fit on the 20k orig
rows (like the real one). Validity test = does it reproduce the real-data sign of PR-31? Arms on `data/sim4`, fold 1, arm-B
recipe: dropout 0.2 vs the existing sim4 student (`_clm_sim4_first_ep10_first`, dropout 0.1) + a seed-1 reference. Read with
`sim_rank.py sim4` (corr with the sim4 Bayes LLR). **Valid** if dropout 0.2 lowers corr by ≥ .001 (real: −0.0008 AUC); then
recipe search moves to sim4 (dropout 0.05, epochs 14, lr 3e-4). Invalid → no sim lab for recipes; close the axis.
In parallel, **PR-32 (real, local GPU): dropout 0.05** (arm-B recipe otherwise, fold 1, seed 0). Bar as PR-31 (solo ≥ .94948
or fold_member ≥ +0.0001). Prior 8%.
| 11-18 11:48 | SIM-6 dropout 0.3 (sim, local; finished before the cancel) | corr .97175, AUC .94924, shared .175/.180 | the sim optimum is ≈ dropout 0.2 (0.1 .9722 / 0.2 .9757 / 0.3 .9718); moot after PR-31 |
| 11-18 12:47 | SIM-6 wave 2 (Kaggle sim6-c, sim world) | EMA 0.99995 over 14 ep corr .97368 (EMA 0.9998 ep10 .97565); gpt2-124M student **.93950** (AUC .94406) | longer EMA horizon worse; the larger base model overfits badly in the sim world (its generator is distilgpt2). Moot for the real recipe after PR-31 |
| 11-18 12:57 | **PR-32 real dropout 0.05** (arm-B recipe, fold 1, seed 0, local) | **0.94733** vs arm B (0.1) 0.94898 | fold_member −0.000033 → **FAIL**. Real dropout curve: 0.05 −0.0017 / 0.1 peak / 0.2 −0.0008 / 0.3 −0.0008 → the default sits at the real optimum; recipe axis closed on real data |
| 11-18 14:05 | **SIM-7 sim4-world lab validity** (sim4 fold 1; refs seed 0/1 corr .93836/.93996, avg .94469) | dropout 0.2 **.94552** (AUC .92661, shared .453/.437 vs .478); dropout 0.05 **.92124** | sim4 says the same as SIM-1 (more regularisation → closer to Bayes) while real data says the opposite (PR-31/32) → **sim4 is not a valid recipe lab either**. Correction (14:30): `sim_ceiling.py` samples at `--temp 0.7` by default and the SIM-4 command had no `--temp`, so sim4 *was* tempered (SIM-1's "T=1" note is unverified) → tempering alone does not explain the reversal; untested differences are top-k 50 truncation, random generation order and the GReaT text/training recipe. Building a third world for a lab whose findings land on an LM leg the pool absorbs (lesson 7) is not worth the remaining days → **recipe-lab axis closed** |

**PR-33 (11-18 14:10, before the number): EMA weights on real data.** Arm-B recipe (compact label-first distilgpt2 ep10, fold 1,
seed 0) scored with an EMA of the weights (`--ema 0.9998`, horizon ~5k steps). Sim: +.0035 corr ≈ a 2-seed average from one run
(variance only; world-independent mechanism). Real reference: arm B .94898, 2-seed mean .94948 (fold_member −0.000003 vs single
−0.000017). **Bar:** solo ≥ .94948 or fold_member ≥ +0.0001. Expectation: solo ≈ +0.0004, fold_member ≈ the 2-seed mean's →
FAIL on the pool half; the read decides whether EMA is the default for any future LM leg (free variance reduction). Prior 5%.
PR-33 Kaggle arms (registered 14:12, same bar and read; kernel `s6e11-pr33`): **b** ep14 + EMA 0.9998; **c** lr 3e-4 + EMA 0.9998
(ep10). Rationale: real ep20 overfit (11-03); the averaged weights may hold the extra fitting without the late-epoch noise.
| 11-18 15:18 | **PR-33a EMA 0.9998 on real data** (arm-B recipe, fold 1, seed 0, local) | solo **0.94905** (arm B .94898) | fold_member **+0.000036** (arm B −0.000017, 2-seed mean −0.000003) → below the +0.0001 bar (**FAIL as registered**), but the first positive own-LM fold read since Day 9; order-redraw noise of this read is ~3e-5, so it is +1.7 sd over arm B. Kaggle arms b/c pending |
- PR-33 replication (15:20, before its number): seed 1 + EMA (`--seed 1 --ema 0.9998 --tag _ema_s1`) paired with `_clm_first_ep10_s1_first`
  (.94890). If its fold_member is again ≥ +0.00003 over its non-EMA seed **and** the 2-EMA-seed mean reaches ≥ +0.0001 → 5-fold
  EMA leg(s) on Kaggle, priced in the full pool (bar +0.0001 over pool_v13b).
| 11-18 16:31 | **PR-33 replication** (seed 1 + EMA vs `_clm_first_ep10_s1_first`; 2-seed means) | s1: EMA **.94912** / plain .94890; fold_member EMA −0.000022 vs plain −0.000063 (seed 0: +0.000036 vs −0.000017); 2-seed means: EMA **+0.000007** (solo .94955) vs plain −0.000001 (.94948) | EMA improves every single run by ~+0.00005 at fold level (replicated) but the 2-seed EMA mean is level with the plain 2-seed mean → EMA ≈ one extra seed for free, which the pool already holds (megayak/masa/gpt2s2026 + ours). **PR-33 FAIL** (bar +0.0001). Keep `--ema 0.9998` as the default for any future LM leg (free variance reduction) |
| 11-18 16:40 | **PR-33 arms b/c** (Kaggle; EMA + ep14 / EMA + lr 3e-4) | solo **0.94808 / 0.94820** (EMA ep10 .94905); fold_member −0.000095 / −0.000050 | **FAIL**: longer or faster fitting still overfits on real data, EMA or not; ep10 lr 2e-4 stays the recipe |

**PR-34 (11-18 16:45, before the number): 5-fold EMA compact label-first LM leg** (arm-B recipe + `--ema 0.9998`, K=4 val/test;
Kaggle `s6e11-clm5f-ema`, GPU0 folds 1-3, GPU1 folds 4-5; ~5.5 h, idle quota). The strongest own LM recipe measured
(fold-level +0.00005 over PR-29's recipe, replicated on 2 seeds). **Bar:** pool_v13b + leg ≥ +0.0001 → submit. Honest
expectation: PR-29's leg added +0.000006, so +0.00001…+0.00004 → FAIL; built because the quota is idle and the leg is the best
own LM file for any finals rebuild. Prior 5%.
| 11-18 16:35 | screen: robust vs sharpened sum of the ep10 LM's 24 per-column LLR terms (fold 1, `f1_val_colllr.npy`) | clip at ±3/2/1/.5: .94841/.9477/.94111/.9294 (plain sum .94843); signed power p .9/1.1/1.2/1.4: .94778/**.94858**/.94833/.94691 | shrinking extreme terms hurts monotonically → the extreme per-column terms are signal, not estimation noise (a sharp generator, as PR-31/32 say). p 1.1 fold_member −0.000026 vs plain sum −0.000038 → +0.00001, null |
- 16:40 local GPU: seed-1 EMA compact LM on folds 2-5 with test (`--seed 1 --ema 0.9998 --tag _ema_s1`, K=4) → with PR-34 a
  2-seed EMA own LM for the finals rebuild (fold 1 val exists; its test still needs scoring). Same PR-34 bar, priced together.
| 11-18 18:45 | fold-2 read of the EMA recipe (local seed-1 EMA leg fold 2 vs PR-29's plain fold 2, `fold_member_eval.py --fold 2`) | solo **.95023** vs .94916; delta **+0.000094** vs +0.000012 | the largest own-LM fold read since Day 9 (+0.00008 over the plain recipe on fold 2; fold 1: +0.00005/+0.00004 on two seeds). Different seeds, so part is seed luck; the 5-fold EMA legs (PR-34 Kaggle + local seed 1) priced in the full pool decide |
| 11-18 19:21 | fold-3 read, same pair (seed-1 EMA vs PR-29 plain) | solo .95560 vs .95550; delta +0.000073 vs +0.000081 | no edge on fold 3. EMA − plain over folds 1/2/3: +0.00005 (2 seeds) / +0.00008 / −0.00001 → mean ≈ +0.00004 at fold level → expected pool-level gain ≈ +0.00002-4 (PR-34 bar +0.0001 likely FAIL, as registered) |

### 11-18 hand-off (19:30, updated at session end)
- **No new best**; pool_v13b 0.952713 (submitted 11-16) stays finals #1. Nothing reached a bar → no submission.
- Closed today: S12-2 self-training (−0.0005 solo), rarity correction (sim +0.0003 with Bayes supervision, real null),
  SIM-6 recipe search (sim winners EMA/dropout 0.2/ep6), PR-31/32 (dropout 0.2/0.3/0.05 all worse on real: 0.1 is the
  optimum), SIM-7 (sim4 also favours regularisation → **no sim world is a valid recipe lab**), PR-33 (EMA: +0.00005 per run
  at fold level, replicated; level with a plain 2-seed mean; ep14/lr3e-4 + EMA worse), per-column LLR clip/power (null;
  extreme per-column terms are signal), S13-1 TE smoothing (sharper TE: null), PR-35 Kumo Tabular (user asked; T4 caps
  context at ~30k; solo .9455, fold_member +0.00002/−0.00001, absorbed).
- Measured facts: in the sim the label-LR stacker is oracle-efficient (gap = member error only); LM–tree errors share only
  .42 correlation; **real data rewards sharper students than any sim world** (less regularisation is never worse there, more
  always is).
- **In flight at session end:** (1) Kaggle `s6e11-clm5f-ema` (PR-34, 5-fold EMA compact LM, K=4 val/test; GPU1 folds 4-5
  ~21:15, GPU0 folds 1-3 ~23:30) → `kaggle kernels output alessandrosanvito/s6e11-clm5f-ema -p kaggle_out/ema5f`, copy
  `_clm_5f_ema_first/` into `results/`, then `python src/assemble_folds.py results/_clm_5f_ema_first ext/own_ema5f/ema5f`.
  (2) local seed-1 EMA leg (`logs/ema_s1_leg.log`, folds 2-5 + test; resumable with the same command:
  `HF_HUB_OFFLINE=1 ~/venvs/lm/bin/python src/clm_leg.py --folds 2 3 4 5 --label first --model distilgpt2 --epochs 10 --ema 0.9998 --seed 1 --k_val 4 --k_test 4 --tag _ema_s1`;
  its fold 1 has val only → score f1 test from `f1_model.pt` before assembling). 20:44: fold 4 OOMed while scoring
  (fragmentation after 3 folds in one process; `f4_model.pt` was saved) → `logs/ema_s1_finish.sh` (20:50) scores f4 val+test
  with the new `src/clm_score_saved.py`, fits fold 5, then scores f1 test (~23:30). If the PC reboots, re-run whatever
  step is missing (a fold with `f{k}_model.pt` but no val/test → `clm_score_saved.py`; no model → `clm_leg.py --folds k`).
  **RESUME:** price with `OMP_NUM_THREADS=4 python src/pool_add_dir.py ext/ds23 ext/own_ema5f` (subtract megayak alone
  +0.000039; PR-29's plain leg gave +0.000006). Bar +0.0001 → rebuild pool_v14 = v13b sources + the EMA leg(s) and submit.
- Fold-level EMA − plain: +0.00005 (f1, 2 seeds), +0.00008 (f2), −0.00001 (f3), −0.00004 (f4) → ≈ seed noise; expect PR-34 FAIL.
- **Next session:** (1) price PR-34 + the seed-1 EMA leg (commands above; expect FAIL). (2) PR-36 (generator-rule scoring)
  FAILED at 21:22 — scoring-time sharpness is closed too. Every axis tried today is closed; remaining untested classes need
  new information (none identified). Finals: pool_v13b #1 by nested CV; hedge choice worth ≤ 1e-5 (11-13 arithmetic).

**S13-1 (11-18 19:35, before the number): is "sharper is better" family-independent?** Digit/per-value TE XGB d3 (`dte_pilot.py`
arm A, fold 1) with TE smoothing m 5 and 2 vs the default 20 (arm A .94948). Bar: solo ≥ +0.0003 and fold_member ≥ +0.0001.
Expectation: TE smoothing is already tuned in public members; ±0.0002. Prior 4%.
| 11-18 19:29 | **S13-1 TE smoothing m 5 / 2** (digit/per-value TE XGB d3, fold 1, vs m 20) | solo .94953 / .94959 (m 20 .94948) | fold_member −0.000075 / −0.000054 (m 20 −0.000039) → **FAIL**: sharper TE buys trees +0.0001 solo that the pool already holds; the "real data rewards sharpness" finding is LM-specific |

**PR-35 (11-18 19:45, user asked; before the number): NVIDIA Kumo Tabular** (`structured-data-models`, OpenMDW licence;
in-context TFM). Fold-1 pilot on Kaggle T4×2 (`kaggle_kernels/s6e11-kumo`): raw 24 fields, context = all 9.35k fold-train
positives + random negatives to 30k / 80k rows, fit-once KV cache, num_estimators 4, val in 10k chunks. **Bar:**
fold_member ≥ +0.0001 → 5 folds + test. Honest expectation: solo ~.946-.948 (TabPFN-3.5 .94717), absorbed like every TFM
here (TabPFN-3/3.5 own and public all 0). Prior 5%.
| 11-18 19:59 | **PR-35 Kumo Tabular** (Kaggle T4, fold 1, raw 24 fields; attention materialises the full matrix: 30k ctx × 4 estimators needs 17.9 GiB, 80k 47.7 GiB → ran 30k ctx × 1 est. (10.6 GB) and 15k ctx × 4 est. (6.5 GB); output columns are ['1.0','0.0'] — take '1.0') | solo **0.94534 / 0.94548** (TabPFN-3.5 150k ctx .94717) | fold_member −0.000013 / +0.000022, joint −0.000051; rho(mega) .948/.953 → **FAIL**. Most decorrelated TFM read here, but weaker solo and absorbed like TabPFN-3/3.5. Larger contexts need A100-class memory; not pursued (TabPFN-3.5 at 150k was absorbed too) |
| 11-18 20:59 | fold-4 read, seed-1 EMA vs PR-29 plain | solo .94997 vs .95033; delta −0.000009 vs +0.000031 | EMA − plain over folds 1-4: +0.00005 / +0.00008 / −0.00001 / −0.00004 → mean ≈ +0.00002 = seed noise. PR-34 (and the 2-seed EMA leg) expected to fail the +0.0001 pool bar; price it anyway next session (cost already paid) |

**PR-36 (11-18 21:05, before the number): score with the generator's sampling rule.** Same fitted model (`_clm_ema_first`
f1_model.pt, EMA arm-B, solo .94905, fold_member +0.000036), same K=4 orders (seed 1): per-token log-probs from the student's
logits / T, truncated to the top 50 value tokens + END and renormalised, tokens outside top-k floored at −14
(`clm_leg.py --score_pt --temp --topk`). Arms: T 0.7 + top-k 50 (GReaT defaults), T 1 + top-k 50. Rationale: real data rewards
sharper students (PR-31/32); PR-16 fed rank features to an LR, this changes the LLR itself. **Bar:** fold_member ≥ +0.0001 over
the T 1 untruncated read of the same model. Expectation: 11-05 temperature scaling of the short-format LM lost pool gain as T
fell; truncation is new. Prior 7%.
| 11-18 21:22 | **PR-36 generator-rule scoring** (EMA f1 model, K=4, top-k 50 renormalised, floor −14; Kaggle) | T 0.7 **0.89696** / T 1.0 **0.87322** vs untruncated 0.94905 | fold_member −0.000083 / −0.000024 → **FAIL**. The student puts too many true tokens outside its own top 50 (PR-16: 0.58/row), so hard zeros become large spurious LLR jumps; the generator's truncation cannot be emulated by a student whose ranks only loosely match its own (same lesson as PR-16). Scoring-time sharpness closed |

## Day 14 (2026-11-19)
- Session 09:20 → 22:00. PC had rebooted overnight (uptime 24 min at 09:21); the local seed-1 EMA finish script died after
  fold 5 val (f5/f1 test missing) → `logs/ema_s1_finish2.sh` scores them.
| 11-19 09:40 | **PR-34 5-fold EMA compact label-first LM** (Kaggle `s6e11-clm5f-ema`; `ext/own_ema5f/ema5f`) | OOF **0.95013** (folds .94907/.94972/.95573/.95070/.94580) | `pool_add_dir ext/ds23 ext/own_ema5f` **+0.000040** vs megayak alone +0.000039 → the leg adds **+0.000001** → **FAIL** (bar +0.0001), as expected from the fold reads |

| 11-19 09:35 | harvest 47 (kernels since 11-18 19:00: megayak per-value digit-TE shallow-tree stack re-run (3 new), yekenot TabM pytabkit .94900, davutkursun "one model, no public inputs" GLM/XGB-GLM/bag .9496-.9507; `ext/ko47`, `ext/ko47_conv`) | — | 8 new incl. megayak **+0.000054** (megayak alone +0.000039) → +0.000015, null. alexchilton 0.9548 / goodpjw 0.95504 / asteriospanoras 0.95496 = LB-board submission blends (no OOF) |

**PR-37 (11-19 09:55, before the number): low-rank class difference** (`src/lora_diff.py`). Every LM here fits P(x|1)
with the full network from 9.35k positives; SIM-2 says the remaining error is estimation error shared by all such fits.
Structural prior: P1 = P0 + a rank-r LoRA deviation. P0 = the fold-1 EMA label-first model read with the y=0 prefix;
the adapter is fitted on the fold-train positives only (still fed the y=0 prefix), epoch picked on 10% held-out positives
(generative LL, no val labels). Score log P1 − log P0, K=4. Arms r 4 and r 16 (alpha 8, all four Conv1D per block, lr 1e-3).
**Bar:** fold_member ≥ +0.0001 (alone or joint with the EMA model's own LLR) → 5-fold leg. Expectation: solo below the joint
LLR (.94905), absorbed unless the rank restriction removes part of the shared error; real data so far rewarded *less*
regularisation (PR-31/32), which argues against. Prior 6%.
| 11-19 09:50 | **pool_v14c** = v13b sources + every bank pooled since 11-16 (own_clm5f, own_ema5f, ds41, ds42_conv, ko36(+conv), ko42_conv, ko43_conv, ds44, ko47(+conv)), C .01 | OOF **0.952722** (v13b .952713) | +0.000009 → below the +0.0001 bar; not submitted. Accumulating ~40 null members sums to null too |
| 11-19 10:12 | **PR-37 low-rank class difference** (Kaggle; base = `_clm_ema_first` f1 model, LoRA on fold-train positives with the y=0 prefix) | r16 **0.94886** (best ep 1 of 20), r4 0.94796 (ep 2); held-out positive LL −72.47 (P0) → −69.10 after 1 epoch, then falls every epoch (overfits from ep 2 at lr 1e-3) | fold_member r16 **+0.000026**, r4 −0.000044 (EMA joint model +0.000036), joint −0.000097 → **FAIL** (bar +0.0001). Fact: ONE epoch of a rank-16 adapter over the y=0 conditional recovers the full joint model's solo (−0.0002); the class difference is low-rank, but coarse epoch picking at lr 1e-3 left the optimum unresolved |

**PR-37b (11-19 10:15, before the number): resolve the LoRA optimum.** Same set-up, lr 2e-4 and 5e-5 (r16), r64 lr 2e-4,
6-8 epochs, held-out LL picks the epoch. Bar as PR-37 (fold_member ≥ +0.0001). Prior 6%.
| 11-19 10:20 | seed-1 EMA leg completed (`ext/own_ema_s1/ema_s1`, OOF 0.94987) priced with PR-34 (2-seed EMA own LM) | — | `pool_add_dir ext/ds23 ext/own_ema5f ext/own_ema_s1` **+0.000044** (megayak alone +0.000039) → +0.000005 → **FAIL**; PR-34 closed |
| 11-19 10:30 | PR-37b local arm r16 lr 2e-4 (held-out LL plateau −69.10 at ep 4) | solo **0.94895** | fold_member −0.000037 (r16 lr 1e-3: +0.000026) → arm-to-arm noise ±6e-5; FAIL. Kaggle arms (r64 lr 2e-4, r16 lr 5e-5) pending |
- Note on pool_v14c (11-19): its top weights are public **wide stacks** (`oof:18_wide_stack` .15, `sameer_wide` .145, `18_wide_mix` .142,
  `am_cv_fortress` .132) whose OOF may carry in-sample meta-weight optimism; pool_v13b holds none (its "stack" names are kernel
  names of base-model banks). For +0.000009 the risk is not worth it → v13b stays finals #1; do not adopt pools with wide stacks.

**PR-38 (11-19 10:33, before the number): digit-TE trees boosted from the LM margin** (lesson 19; `dte_pilot.py --margin`).
Arm A recipe (XGB d3, 72 fold-safe TE columns, fold 1) with base_margin = Platt(mean of own EMA 5-fold LM + megayak LM OOF
log-odds). The trees then fit the LM's residual instead of y, a different function than the linear stack of the two.
(S8-4 boosted from the *stack* over members, not from an LM over raw features.) Paired ref: arm A .94948 (same ES on val, as A).
**Bar:** fold_member ≥ +0.0001 → 5-fold leg. Expectation: solo ≈ the LM+trees stack; pool gain small since the pool holds
both families. Prior 8%.

**PR-39 (11-19 10:38, before the number): clean low-rank prior = negatives-only base + positive LoRA.** PR-37's base had seen the
fold-train positives (LAB1 prefix), so its shared layers already encode them. Here P0 = compact LM fitted on the 25% negative
subsample only (`clm_leg.py --pos_frac 0 --ema 0.9998`, fold 1, seed 0), then `lora_diff.py` r16 (lr 2e-4, 6 ep, held-out LL
pick). Bar: fold_member ≥ +0.0001. Expectation: solo below the joint (.94905); the prior only helps if the joint fit's
positive-side estimation error is what the pool shares. Prior 7%.
| 11-19 10:50 | **PR-37b Kaggle arms** (r64 lr 2e-4 best ep 4; r16 lr 5e-5 best ep 8) | solo **0.94894 / 0.94820** | fold_member −0.000061 / −0.000011 → **FAIL**; LoRA arms span −0.00006…+0.00003 = noise around the joint model's read. PR-37 closed: the low-rank class difference recovers the joint LM's information, not more |
| 11-19 10:50 | **PR-38 digit-TE trees boosted from the LM margin** (fold 1; margin = Platt(mean of own EMA LM + megayak LM), val AUC .94947) | solo **0.94990** (138 trees; arm A .94948) | fold_member −0.000044 (arm A −0.000039) → **FAIL**. Starting from the LM margin the trees find only +0.0004 of residual in 138 rounds, which the pool's linear LM+trees combination already has |
| 11-19 12:15 | **PR-39 negatives-only base + positive LoRA** (fold 1; base = `_clm_negonly_first` EMA fit on the 25% negatives only, 55 min; r16/r64, lr 2e-4, 6 ep) | solo **0.94615 / 0.94604** (held-out positive LL −69.87 vs −69.10 over the joint base) | fold_member −0.000078 / −0.000046 → **FAIL**. A base that never saw positives is a *worse* prior: the joint fit's shared layers carry positive information a rank-64 adapter cannot add back. The low-rank-prior axis is closed (PR-37/37b/39) |

**PR-40 (11-19 12:25, before the number): marginalise column orders per class.** Every compact-LM read averages the per-order
LLR (mean_k [l1_k − l0_k]); the likelihood of an orderless row is the order *mixture*, log mean_k P(x|y,order_k), per class
(lesson 14's logsumexp). Same EMA f1 model, K=16 shared orders (`src/order_marg.py`). **Bar:** lse − mean fold_member ≥ +0.0001.
Expectation: K=16 vs K=3 was null (PR-11); this changes the estimator, not K. Prior 4%.
| 11-19 13:05 | **PR-40 per-class order marginal** (EMA f1 model, K=16 shared orders) | mean-LLR K4/8/16 .94897/.94911/.94918; lse .94892/.94908/.94916; corr(mean, lse) **.9999** | fold_member mean +0.000011 / lse −0.000057 → **FAIL**: the two estimators are the same ranking; (the 7e-5 spread between two corr-.9999 columns is the fold_member instrument's own noise) |

**PR-41 (11-19 13:15, before the number): trees over the LM's per-column evidence.** OOF per-column LLR terms (24 per row, K=4,
label-first, from the local seed-1 EMA fold models; `src/clm_colterms.py`) added to arm A's features (+ their sum) in the
digit-TE XGB d3 (fold 1, `dte_pilot.py --terms`). The linear stack sees only the LM's total; trees can reweight and interact
the LM's per-field evidence with the digit-TE features (the 11-18 colllr screens were monotone transforms of the sum only).
Bar: fold_member ≥ +0.0001. Expectation: absorbed (PR-38 boosting from the LM total found +0.0004 solo, nothing in the pool).
Prior 4%. Caveat: train-row terms come from fold models that saw fold-1 rows (standard 2nd-level leakage, mild).
| 11-19 14:20 | **PR-41 trees over the LM's per-column evidence** (OOF terms from the seed-1 EMA fold models; sum-of-terms per fold .94890/.95029/.95554/.95014/.94584 = the LM's own reads, decomposition verified) | arm AT solo **0.94945** (174 trees; arm A .94948) | fold_member −0.000016 (arm A −0.000039) → **FAIL**. Given the 24 LM evidence terms + digit TEs, XGB d3 does not even reach the linear LM+trees stack; no non-additive structure in the LM's evidence that a tree can use. Asset kept: `results/_clm_ema_s1_first/colterms_oof.npy` |

### 11-19 hand-off (14:35)
- **No new best**; pool_v13b 0.952713 (submitted 11-16) stays finals #1. Nothing reached a bar → no submission.
- Closed today: PR-34 + seed-1 EMA legs (2-seed own EMA LM +0.000005 over megayak), harvest 47 (+0.000015), pool_v14c
  (everything since v13b, +0.000009; also leans on public wide stacks → rejected on risk), PR-37/37b/39 (low-rank class
  difference: a rank-16 adapter over the y=0 conditional recovers the joint LM in one epoch, but adds nothing; a
  negatives-only base is a worse prior, −0.003 solo), PR-38 (digit-TE trees boosted from the LM margin, +0.0004 solo over
  the margin, absorbed), PR-40 (per-class order marginal ≡ mean LLR, corr .9999), PR-41 (trees over the LM's 24 per-column
  evidence terms: no non-additive structure).
- Measured facts: the class difference of the LM is low-rank and learned in ~1 epoch from 8.4k positives (held-out positive
  LL −72.47 → −69.10); the fold_member instrument separates two corr-.9999 columns by up to 7e-5 (noise floor ≈ 0.6 × bar).
- Tools added: `src/lora_diff.py`, `src/order_marg.py`, `src/clm_colterms.py`; `dte_pilot.py --margin/--terms`;
  `clm_leg.py --pos_frac 0` works (negatives-only base); Kaggle `kaggle_kernels/s6e11-pr37`.
| 11-19 14:50 | finals bookkeeping: paired row bootstrap (200×, stratified) of pool OOFs vs v13b | v11 −0.000007 (sd .000029, P>v13b .41), v12 −0.000007, **v14c +0.000010 (sd .000030, P .59)**, v10 −0.000094 (P .03) | v11 / v12 / v13b / v14c are statistically one candidate (|Δ| ≤ 0.35 sd); only v10 is separably worse. The finals choice among them is risk-driven, not score-driven → v13b (no public wide stacks, 5-fold test files) stays #1 |

**PR-42 (11-19 15:05, before the number): exact mixture-likelihood semi-supervision.** Label-first compact LM (EMA arm-B recipe,
fold 1, seed 0 → paired with `_clm_ema_first` .94905, fold_member +0.000036) + 25% of the test rows unlabeled, each trained by
−log[P(y=1, x) + 4·P(y=0, x)] (the model's own posterior in every step; ×4 undoes the 25% negative subsample for true-prior
rows). `clm_leg.py --mix_test 0.25`. Differs from every closed variant: PR-19/SIM-3 trained label-free rows as a separate
*marginal* mode (no gradient through the conditionals the Storyteller reads), 11-04/S12-2 used a frozen teacher's labels.
This is the textbook generative semi-supervised MLE whose gradient reaches P(x|1) from the ~1.25k hidden test positives.
**Bar:** fold_member ≥ +0.0001 over `_clm_ema_first` (or solo ≥ .94955). Expectation: SIM-3 says unlabeled rows carry no
usable information here; prior 5%.
- PR-42 dose arms (15:15, same bar/read): Kaggle `s6e11-pr42` mix_test 1.0 (`_mix100`) and 0.5 (`_mix50`), fold 1, seed 0.
| 11-19 16:35 | **PR-42 mixture-likelihood semi-supervision, 25% of test** (local; 75.7k unlabeled rows, fit 1.9 h at 325 rows/s) | solo **0.94918** vs paired EMA arm 0.94905 (+0.00013, inside seed spread ~.0002) | fold_member **−0.000074** (paired +0.000036) → **FAIL**. Even the exact generative EM objective adds nothing the pool can use (consistent with SIM-3). Kaggle dose arms (50% / 100%) pending |
| 11-19 16:45 | screen: positives where the LM (own EMA 5-fold) and the digit-TE trees (megayak glm_boost) disagree most (300 each way, rank difference) | feature medians / category mixes of "LM-only" vs "trees-only" positives differ only mildly (customer_age 57.5 vs 52.5, channel Online .41 vs .31) | no artifact or segment that one family systematically misses; disagreement is row-level noise (consistent with the residual scans) |
| 11-19 16:50 | submission sanity: `submissions/pool_v13b.csv` (submitted) vs `results/test_pool_v13b.parquet` | ids = sample_submission ids, Spearman 1.0 | finals #1 file verified |
| 11-19 20:05 | **PR-42 dose arms** (Kaggle, fold 1, seed 0; 150k / 300k unlabeled test rows) | 50% **0.94912**, 100% **0.94831** (25% .94918; paired EMA .94905) | fold_member +0.000032 / **−0.000101** (25% −0.000074) → **FAIL**, no dose response (the full test set hurts solo −0.0007). Exact generative EM on the hidden test positives is closed; semi-supervision is now closed in every form (label-free mode, frozen-teacher soft/hard labels, own-posterior mixture likelihood) |
- 20:10 hand-off addendum: PR-42 closed (all doses). Session total: 9 pre-registered own levers + 1 harvest, all null; finals #1 stays
  pool_v13b (verified). Untested classes that remain: none with a mechanism the SIMs leave room for. The private LB among honest
  teams sits at the shared-estimation-error frontier (SIM-2), where the finals choice is risk-driven (no wide stacks, 5-fold test files).

## Day 15 (2026-11-20)
- Session 08:59 → 22:00. PC had rebooted overnight again (uptime 29 min at 08:59). LB top 0.96052 (probing; honest public
  nested CV ≈ .9526, e.g. dhananjayk2609 Part 3 .95259, mathsonchain .95262).
- New public fact (wenimohamed "39,149 zero-fraud rows", 11-19): **structural zero-fraud zones**. Z1 `merchant_risk_score < 13.1`
  (12,736 train rows, 0 frauds); Z2 `velocity ≤ 4.1 & mrs ≤ 20`; Z3 all 8 risk flags clear & `velocity ≤ 4.1 & mrs < 34.8`;
  Z4 clear & `velocity ≤ 6 & mrs ≤ 25`. Union 39,149 train rows, 0 frauds (pool_v13b expects 4.9). The original data has 3
  frauds in Z1∪Z2 (1,290 rows) → a generator artefact (top-k truncation of the fraud branch), not a rule of the source data.
  Lesson 15 checked the original's rules, not the *synthetic* support; add "min/max of each numeric among positives vs
  negatives" to the day-1 screen.
| 11-20 09:05 | **zone floor on pool_v13b** (`src/zone_floor.py`, rows in zones ranked below all others) | in-sample (public edges, all 4 zones) **+0.000054** | `src/zone_nested.py` (edge = min mrs among the training folds' positives in the zone, refit per fold, 3 fold seeds): **Z1 +0.000031 (15/15 folds up), Z1+Z3 +0.000046 (15/15), all four +0.000004 / −0.000135 / −0.000114** (Z2/Z4 edges sit on val positives). Stacker-feature version (LR on logit + zone dummies) +0.000000 (log loss does not reward the floor). → Z1+Z3 floor adopted as a finals post-process: `submissions/pool_v13b_z13.csv` (edges 13.1 / 34.8 on full train; 15,312 test rows = 5.1%) |
| 11-20 09:07 | nested zero-cell miner (`src/zero_mine.py`: 1-D and 2-D cells with 0 positives and pool-expected ≥ 8, refit per fold); integer-part (first-token) cells with 0 positives | no cell anywhere reaches pool-E ≥ 8; integer-part zero cells top out at E ≈ 3 (chance at this many tests) | the zones are the only large truncation zeros visible in ≤ 2-D marginals |
| 11-20 09:10 | generalised zones, nested: (a) decision-tree pure-negative leaves (msl 500, d 6/10); (b) Pareto front of positives in (velocity, mrs), per flag stratum (none / clean / n_flags), margins 0…(2, 4) (`src/zone_pareto.py`, 3 fold seeds) | (a) d6 +0.000016 (157 rows), d10 **−0.0084** (175 val positives in "pure" leaves); (b) every variant ≤ +0.000009, mostly −0.0001…−0.0012 | **FAIL**: empirical support edges sit on held-out positives; only the coarse Z1/Z3 edges are hard. Exact-value / decimal / last-digit cells: min z −2.25 over all (pool calibrated at value level, no further zeros) |
| 11-20 09:10 | harvest 48 (kernels since 11-19 20:00; `nb/ko48`): wenimohamed BPE/RealMLP/TabM pack (`ext/ds48/weni`, 7 members .9437-.9509), malyshev/goodpjw/sriram ladders (test-only), muhakabartay own-models and FinTFM, dhananjay Part 3 wide stack (nested .95259), mathsonchain report (mean of 2 wide stacks .95262 + zones) | — | weni pack with megayak `pool_add_dir ext/ds23 ext/ds48/weni` +0.000039 = megayak alone → **+0.000000**, null |

**PR-43 (11-20 09:12, before the number): 10-fold own LM leg** (11-17 queue item 5, never run). PR-34's recipe exactly
(`--label first --epochs 10 --ema 0.9998 --k_val 4 --k_test 4`), but `StratifiedKFold(10, seed 42)`: each model sees 90% of
the positives instead of 80% (+12.5%; task is positive-limited, ≈ −0.0013 per halving). Kaggle `s6e11-clm10f-a` (folds 1-5)
and `-b` (6-10), 2×T4 each, using this week's leftover GPU quota (resets 11-21). **Bar:** `pool_add_dir ext/ds23 <10f leg>`
≥ +0.000139 (megayak alone +0.000039, i.e. the leg adds ≥ +0.0001); also report it as a *replacement* for own_ema5f. Expectation:
solo ≈ .9503 (+0.0002 over PR-34's .95013), pool +0.00001…+0.00003 (lesson 7: improved legs are absorbed). Prior 5%.
| 11-20 09:14 | **zone-aware stacker** (`src/zone_meta.py`, cached v7 matrix, C .01, nest5 seeds 7/13/99; zone = Z1∪Z3 public edges) | full fit .952666 → floored **.952702**; meta fit on non-zone rows only .952676 → floored **.952720** | fitting the meta on non-zone rows adds +0.000018 over full-fit + floor (noise level, but principled: the zone rows are known negatives and only pull the log loss). Follow-up: label-free low-score exclusion (below) |
| 11-20 09:20 | focused stacker (`src/focus_meta.py`): meta fit only on rows above the q-quantile of the label-free consensus score (mean member rank-logit), zones excluded, applied to all rows, zones floored (v7 cache) | q .1/.3/.5/.7 floored .952712/.952696/.952695/.952682 (zone-only exclusion .952720) | **FAIL**: excluding further low-score rows loses; only the known-negative zone rows are worth dropping from the meta fit |
| 11-20 09:28 | **pool_v13b_nz** = pool_v13b's member matrix (`results/pool_lab_v13b.npz`, 186 members), nested LR C .01 fitted on non-zone rows only, Z1∪Z3 rows floored on OOF and test (`src/pool_zone_final.py`) | OOF **0.952783** (v13b .952713; v13b + floor only .952758) | paired stratified bootstrap vs v13b **+0.000071, sd .000023, P>0 1.00** (3 sd). Test Spearman vs v13b .99983; zone rows 5.11% of train and of test. **New best OOF → submitted 09:29 (finals #1 candidate)**. Edge choice: nested edge refit (above) reproduces the floor gain, so the full-train edges 13.1 / 34.8 carry little selection optimism |
| 11-20 09:35 | non-zone meta variants on the v13b cache (`src/nz_variants.py`, all floored at Z1∪Z3) | exclude Z1-Z4 from the fit C .01 **.952761**; exclude Z1∪Z3 C .005 .952763, C .02 .952781 (C .01 .952783) | the exclusion part is noise-level: dropping 3.4k more known-zero rows moves it −0.000022. Robust part of pool_v13b_nz = the floor (+0.000045); the non-zone fit (+0.00002…0.000025 on v7 and v13b) is a coin flip with a positive lean. Keep v13b_nz (C .01). No-negative regions: rows with all 6 flags + cvv + disputes (n_flags 6) are 12/12 fraud, pool .989; nothing to lift |
| 11-20 09:43 | **pool_v14d_nz** = v14c sources minus public wide stacks (`--drop … wide fortress _stack_`, 217 members, `results/pool_lab_v14d.npz`), non-zone fit + floor | OOF **0.952792** (raw .952738) | same tier as v13b_nz (+0.000009); test Spearman vs v13b .9995. Finals #2 candidate (not submitted yet) |

**PR-44 (11-20 09:47, before the number): zone-free digit-TE trees.** The 35.8k zone rows (all negatives) enter every
fold-safe TE of the values they carry (low velocity / low mrs values, all-clear flags), pulling those encodings toward 0 for
the non-zone rows that share the value; shallow trees only partly undo it. Arm A of `dte_pilot.py` (XGB d3, 72 TE columns,
fold 1) with TEs and trees fitted on non-zone rows only (`--nozone`); val read with zones floored on both arms (paired).
**Bar:** solo (floored) ≥ +0.0003 over arm A floored → fold_member read; fold_member ≥ +0.0001 → 5-fold leg. Expectation:
dilution is ≤ 5% of rows and a d3 tree splits on mrs anyway → ≈ 0. Prior 4%.
| 11-20 09:55 | **PR-44 zone-free digit-TE trees** (fold 1, arm A, TEs + trees on non-zone fold-train rows, 28.6k rows dropped) | floored **0.94939** vs arm A floored 0.94955 (raw .94904 / .94948; non-zone rows only .94659 / .94676) | **FAIL** (−0.00016): the zone rows are useful training negatives for the encodings and trees; the dilution story is wrong |
| 11-20 09:45 | pool_v14d_nz submitted (finals #2 candidate; selectable) | — | — |
| 11-20 09:56 | Z3-like rectangles per flag-count stratum on top of pool_v13b_nz (n_flags 0/1/2 × velocity ≤ 1…10, mrs < per-fold edge, 3 fold seeds) | every other rectangle −0.000006…−0.000225 (Z3 itself +0.000000, already in) | **closed**: Z1 + Z3 is the complete robust zone set; further rectangles sit on positives |
| 11-20 09:59 | members' rank-logits recomputed within non-zone rows (zone rows at the min), nz fit + floor (`src/nz_rerank.py`) | **0.952587** (v13b_nz .952783) | **FAIL** (−0.0002): the global rank scale is better; the zone rows' share of the low ranks is information, not distortion |
| 11-20 10:00 | Z2/Z4 with margins below the per-fold edge (1.8/0.5 = public's, 2, 3, 5) on top of pool_v13b_nz, 3 fold seeds | seed 42 ≤ +0.000009; seeds 7/13 **−0.00008…−0.00019** (2-4 val positives floored at every margin) | **closed**: the Z2/Z4 edges rest on 1-2 positives each, so a fold that holds them moves the edge by > 5 points; the public's Z2/Z4 add risk, not score. Finals keep Z1+Z3 only |
| 11-20 10:16 | harvest 48b: muhakabartay "own models only" kernel output (`ext/ko48/muha`: glm_keys .95015 / glm_art .95062 / glm_tok .95083 / glm_boost .95092 / lgb_l4 .95043 / realmlp_emb .94949; GLMs on value keys + pooled artefacts + GPT-2 token keys, inner-ES boosters) priced with `src/pool_add_nz.py` (base v13b_nz .952783) | each −0.000031…+0.000012 | together **−0.000004** → null; the honest public single-model frontier is already in the pool |
| 11-20 10:19 | size-based nested zero-cell miner (`src/zero_mine_n.py`: 1-D/2-D cells, 16 quantile bins, 0 training-fold positives and ≥ n_min rows → floored on val; on top of pool_v13b_nz) | n_min 1000/2000/4000: **−0.0038…−0.0041 / −0.0023…−0.0034 / −0.00036…−0.00057**, 0/5 folds up at every setting (val positives in "zero" cells 68/42/8) | **FAIL**: low-rate cells reach 0 positives by chance at these sizes; blind mining cannot tell them from true truncation zeros. Z1/Z3 are special (truncation story + nested edge refit); zone search is closed |
| 11-20 10:24 | finals hedge value (`src/hedge_value.py`: E[max(A,B)] − E[A], A = v13b_nz, normal approx, bootstrap sd scaled to 240k private rows) | v14d_nz **+0.000023** (Δ +0.000009, sd .000045); v13b without zones +0.000001; ladder steps toward the LM w .05/.1/.2 ≤ +0.000001 | finals = **v13b_nz + v14d_nz** (both submitted). A same-mean pool with a different member set is the best hedge; LB-style ladders are worth nothing on OOF |

### 11-20 hand-off (10:25, mid-session)
- **New best pool_v13b_nz 0.952783** (+0.000071 vs v13b, bootstrap sd .000023), submitted 09:29. Finals = **v13b_nz (#1) +
  v14d_nz (#2, 0.952792, submitted 09:45)**; both carry the Z1+Z3 floor. Recipe: `src/pool_zone_final.py <cache> <out>`
  (non-zone meta fit + floor); member pricing on this framework: `src/pool_add_nz.py <dirs> [--each]` (base .952783).
  Package: `kaggle.stacking.nested_lr_stack(..., fit_mask=)` and `floor_rows`.
- Closed today: zone generalisations (Z2/Z4 with any margin, Pareto fronts, tree leaves, stratum rectangles, size-based
  zero cells), focused meta, within-non-zone rerank, PR-44 zone-free TE trees, harvests 48/48b.
- **In flight:** PR-43 10-fold own LM leg on Kaggle (`s6e11-clm10f-a` folds 1-5, `-b` folds 6-10; started 09:13, ETA
  ~15:30). **RESUME:** `kaggle kernels output alessandrosanvito/s6e11-clm10f-{a,b} -p ext/own_10f_{a,b}`; assemble OOF
  (val files are per 10-fold in `np.flatnonzero(folds10 == k)` order, StratifiedKFold(10, seed 42) on id-sorted y) and test
  (mean over 10 folds) into `ext/own_10f/oof.npy` + `test.npy`; then `python src/pool_add_nz.py ext/own_10f` (bar: ≥ +0.0001).
| 11-20 10:57 | non-zone fit vs full fit, both floored, v13b cache, 3 more nested-split seed triples (`src/nz_seeds.py`) | (1,2,3) +0.000021, (4,5,6) +0.000010, (21,22,23) +0.000014 (orig 7/13/99 +0.000025) | the non-zone fit is a small **consistent** positive (4/4 seed triples, mean +0.000018); the split noise moves both arms by ±0.00001 |
| 11-20 11:05 | pool_v13b_nz with 9 nested-split seeds (45 meta fits; `NZ_SEEDS` in `src/pool_zone_final.py`, now built on `nested_lr_stack(fit_mask=)`) | OOF **0.952782** (3 seeds .952783) | meta-seed averaging adds nothing; the submitted 3-seed file stays |
| 11-20 11:11 | member transform on the nz framework (`src/nz_transform.py`) | probit(rank) .952464, 1.6·probit .952734, logit + 0.01·logit³ .952740 (logit .952783) | **FAIL**: both lighter (probit) and heavier (cubic) tails lose; logit(rank) stays |
| 11-20 11:15 | harvest 49 (kernels/datasets since 09:00): mayankraaz Fraud Lab (3-fold seed-2026 on an 80% subset, not the community folds, ≤ .9504), sarveshchhetri shallow boosting (submission only), malyshev probe/ladder datasets (test-only) | — | nothing stackable → null |
| 11-20 11:13 | support tails: rows outside the training-fold positives' [min, max] per numeric column floored on val (on top of pool_v13b_nz, 3 fold seeds) | every column −0.00007…−0.00023 (the tail's own extreme positive lands in val), all together **−0.0005…−0.0007** | **FAIL**: a 1-D range edge set by a handful of positives is not a truncation edge (mrs < 13.1 is the only one, already in Z1) |

**PR-45 (11-20 11:20, before the number): truncation renormalisation of the LM's fraud branch.** The generator's fraud
branch has zero mass on `merchant_risk_score` first tokens 0-12 (Z1); the student puts mass q₁(ctx) there, so its
P(x|1) on every non-zone row is too small by the context-dependent factor (1 − q₁). Corrected LLR = LLR − log(1 − q₁) at the
mrs position, per order (K=4, same orders as the stored read). Seed-1 EMA f1 model (`_clm_ema_s1_first`), fold-1 val,
both arms floored. **Bar:** q₁ must be material (median > 0.01) for a test at all; then solo ≥ +0.0003 → fold_member;
≥ +0.0001 there → 5-fold re-score of the 5 local fold models. Expectation: the student never saw a fraud row with mrs < 13.1,
so q₁ is probably tiny. Prior 4%.
| 11-20 11:28 | **PR-45 truncation renormalisation** (seed-1 EMA f1 model, K=4, fold-1 val; `src/trunc_renorm.py`) | q₁ (fraud-branch mass on mrs tokens 0-12) median **0.0012**, p90 .0014, max .0023; AUC .94912 → .94912 | **FAIL** at the first gate: the student already puts ~0 fraud mass below the edge; the truncation is learned, so the zone's value is only in the *ranking floor* (the model's tiny-but-nonzero scores vs other low rows), not in the LM's likelihood |
| 11-20 11:28 | LM "impossible-for-fraud" floor: rows whose most negative per-column LLR term (seed-1 EMA OOF colterms) is in the bottom 0.05-1% floored on top of pool_v13b_nz | min terms only reach −4 nats (column 11 = mrs dominates); those rows hold positives at the pool's expected rate (1/333 … 5/6642) → −0.000003…−0.000225 | **FAIL**: outside Z1/Z3 no row is 'impossible' to the LM either; the zones are the whole truncation signal |
| 11-20 11:32 | two-region stacker (separate nz LRs below/above the median or 80th pct of the label-free consensus score; log-odds joined; `src/two_region.py`) | q .5 **.952625**, q .8 .952428 (v13b_nz .952783) | **FAIL**: the region split breaks cross-region calibration and the low region has too few positives (156) for its own weights |
| 11-20 12:47 | harvest 50 (since 11:15): asteriospanoras / goodpjw board files (LB-fitted, test-only), davutkursun depth study + one-XGBoost re-runs (already in ko47) | — | nothing new → null. PR-43 kernels still running at 12:45 |
| 11-20 14:50 | PR-43 half read (kernel b, 10-fold folds 6-10 = 350k rows; kernel a still running) | 10-fold .95067 vs PR-34 5-fold .95049 on the same rows: paired **+0.00022** (sd .00029) | exactly the learning-curve prediction (+12.5% positives ≈ +0.0002 solo); the pool read waits for folds 1-5 |
| 11-20 15:22 | **PR-43 10-fold own LM leg** (Kaggle, folds .94865/.94941/.95206/.94927/.95112/.95985/.94610/.95482/.94301/.95011; `ext/own_10f`) | OOF **0.95038** (5-fold PR-34 .95013: +0.00025 solo, as the learning curve predicts) | `pool_add_nz` on v13b_nz: **+0.000012** (5-fold leg −0.000007, both +0.000005) → **FAIL** (bar +0.0001). Lesson 7 again: the +12.5% positives improve the leg, the pool already holds that information through the public LMs |
| 11-20 17:29 | harvest 51: megayak RealMLP member update (`ext/ds51/mrm`: `mlp` 8-seed 2-epoch .95017, **`mlp4` 4-epoch 2-seed .94463, maxcorr .939**), zohrab honest GLM-offset + LM stack (artifacts = goodpjw series, all duplicates) | `pool_add_nz` on v13b_nz: mlp +0.000005, **mlp4 +0.000069**, both +0.000052 | mlp4 across nested-seed triples (`src/seed_check.py`): (1,2,3) +0.000082, (4,5,6) +0.000052, (21,22,23) +0.000060 → consistent. A weaker, longer-trained RealMLP that differs in kind from the LM/TE families (lesson 18: a weak MLP was a bug, not a verdict) |
| 11-20 17:44 | **pool_v15_nz** = v13b members + mlp4 (`results/pool_lab_v15.npz`), non-zone fit + floor | OOF **0.952852** (v13b_nz .952783: paired bootstrap **+0.000069, sd .000033, P>0 .995**; vs v13b +0.00014) | **new best → submitted 17:47, finals #1**. Hedge twin v15d_nz (v14d + mlp4) .952811: on the larger v14d set mlp4 adds only +0.000019 (so part of the v13b gain may be selection noise; the seed checks say it is not split noise) |
| 11-20 17:50 | finals hedge vs A = v15_nz (`hedge_value` logic) | v13b_nz +0.000003, **v14d_nz +0.000006**, v15d_nz +0.000003 | **finals = v15_nz (#1) + v14d_nz (#2)**, both submitted |

**PR-46 (11-20 17:55, before the number): own RealMLP, longer training.** Harvest 51 showed megayak's RealMLP at 4 epochs
(2 seeds, solo .9446) adds +0.00006-0.00008 to v13b_nz while the 2-epoch 8-seed version (.9502) adds nothing: longer training
makes the MLP less LM/TE-like. Own re-implementation (`kaggle_kernels/s6e11-rmlp-ep/rmlp_job.py`: same inputs — raw, integer
parts and cents as categories, quantile bins, 2 TE'd crosses; RealMLP_TD n_ens 8, no early stopping, last epoch; 5-fold
community split; test = fold-model mean), Kaggle 2×T4: arm A = 4 epochs seed 100 (an independent seed of the kind that paid),
arm B = 8 epochs seed 100 (does the trend continue?). **Bar:** `pool_add_nz` on top of **v15_nz** (which holds mlp4) ≥ +0.0001
for either arm or both together. Expectation: A ≈ +0.00002 (one more seed of a member already in), B unknown. Prior 12%.
| 11-20 18:11 | **PR-46 arm A** own RealMLP ep4 seed 100 (local RTX 2060, 2.7 min/fold; `ext/own_rmlp`) | OOF **0.94406** (megayak mlp4 .94463) | on v15_nz (holds mlp4): **−0.000007** → FAIL at the bar; on v13b_nz alone: **+0.000058** (mlp4 +0.000069) → the kind replicates independently, so v15_nz's gain is real; it saturates with one member. Rank-average of both ep4 runs as one member on v13b_nz +0.000038 (member-level noise ±0.00002). Kaggle GPU quota exhausted at 17:51 (resets 11-21) → PR-46 runs locally |
| 11-20 18:38 | **PR-46 arm B** own RealMLP ep8 seed 100 | OOF **0.91492** (folds .908-.921) | on v15_nz **−0.000013** → **FAIL**: 8 epochs overfit far past the useful point; ep4 is the sweet spot (ep2 .9502 adds 0, ep4 .944 adds +0.00006, ep8 .915 adds 0). ep4 seeds 101/102 still queued locally |

**PR-47 (11-20 18:45, before the number): RealMLP epoch sweep for pool diversity.** ep2 adds 0, ep4 +0.00006, ep8 0 →
the pool gain peaks somewhere in 3-6 epochs. Arms ep3 / ep5 / ep6 (seed 100, same job, local). **Bar:** any arm on v15_nz
≥ +0.0001, or replacing mlp4 in v13b_nz by a better arm ≥ +0.00003 over mlp4's +0.000069. Expectation: a smooth bump,
best arm within ±0.00002 of ep4. Prior 10%.
| 11-20 19:34 | PR-46 extra seeds + PR-47 ep3 (local) | own ep4 s101 .94381, s102 .94406; ep3 s100 **.94840** | ep3 on v13b_nz **+0.000018** (ep4 +0.000058, mlp4 +0.000069); own 3-seed ep4 rank-average on v15_nz **−0.000007** → more seeds of the paying kind add nothing (one member saturates it). ep5/ep6 running |

### Weekend plan (user, 11-20 19:34: session window extended to **Mon 11-23 20:00**; competition deadline 11-30)
Today's lesson: a member trained *differently* (RealMLP overfit to 4 epochs) paid where 40 LM variants did not → sweep
training length / regularisation / input set **across families** and price every arm in the pool (`pool_add_nz` /
`seed_check.py` on the v15 cache, base .952852). Queue, cheapest first (one GPU job at a time; ≤ 8 CPU threads):
1. RealMLP axes beyond epochs (local, ~15 min each): no label smoothing; lr ×2; raw columns only (no int/cents cats, no TE);
   wider [1024,512,256]; n_ens 1 (less averaging = more overfit).
2. Trees overfit on purpose (CPU): XGB/LGBM depth 8-12, no early stopping, many rounds, on raw and on digit-TE inputs.
3. TabM (pytabkit) at 2/4/8 epochs; CatBoost exact-value cats, no early stop.
4. Kaggle GPU (quota back Sat): the compact LM **under**-trained (ep1-2 at lr 2e-4) and over-trained (ep20+) 5-fold legs —
   priced in the pool, not solo (ep20 was priced on v7 only).
5. Harvest ≤ 2×/day; finals stay v15_nz + hedge unless a pool beats it by ≥ +0.00005 with a paired bootstrap P > .95.

**PR-48 (11-20 19:37, before the number): trees overfit on purpose.** XGB on raw columns (categoricals native), depth 10,
lr 0.05, 1500 rounds, **no early stopping**, min_child_weight 1, subsample/colsample .8 (`src/overfit_trees.py`, 5-fold,
test = fold mean). Day 1 rejected deep trees on solo AUC (d6 .9468 < d2); they were never priced in the pool. **Bar:**
on v15_nz ≥ +0.0001 (seed_check, seeds 7/13/99). Expectation: solo ~.940; pool +0…+0.00003. Prior 8%.
| 11-20 19:47 | **PR-48 XGB depth 10, 1500 rounds, no ES** (raw columns) | OOF **0.93357** | on v15_nz **−0.000011** → **FAIL**: an overfit tree is not a different kind (the d14 arm is skipped). The RealMLP gain is specific to the MLP's own inductive bias, not to overfitting as such |

**PR-49 (11-20 19:55, before the number): RealMLP axes at ep4.** Arms (seed 100, each vs ep4 s100 = +0.000058 on v13b_nz):
`_nols` label smoothing 0; `_lr2` lr ×2; `_wide` hidden [1024,512,256]; `_ens1` n_ens 1; `_raw` raw columns only (no int/cents
categories, quantile bins or TEs). **Bar:** an arm on v15_nz ≥ +0.0001, or on v13b_nz ≥ +0.0001 (i.e. a better replacement
for mlp4). Expectation: one arm ±0.00003 around ep4; `_raw` most different. Prior 10%.

## Day 16 (2026-11-26)
- Session 08:55 → 22:00 (user: "until 10pm, goal is winning"). Sessions 11-23 to 11-25 committed nothing: hard cuts on
  11-24 09:21 and 11-25 20:02 (PR-49 never ran; `logs/pr49_*` empty). No sudo → no `nvidia-smi -pl`; **all GPU work goes to
  Kaggle today** (weekly quota reset 11-21, unused since), local box only runs CPU pricing at ≤ 4 threads.
- Harvest 52 (`nb/ko52`, 7 kernels 11-25/26): monya1 / mzishran / areebbb / dennis6886 = test-only rank ladders and
  extrapolations of public submissions (LB 0.9569-0.9573, LB-fitted); sirrajnish tiered Z1-Z4 floor (Z1/Z2 below Z3/Z4;
  our Z1+Z3 floor already covers the robust part); TabH2O demo. No new community-fold OOF → **null**.
| 11-26 08:58 | PR-47 ep5 (seed 100, OOF .93703, maxcorr .895) priced on v13b_nz | **+0.000015** (ep4 +0.000058, ep3 +0.000018); ep6 OOF < .93, filtered | **FAIL**: the epoch bump peaks at ep4; mlp4 stays the one RealMLP member |
- PR-49 (registered 11-20, unchanged bar) pushed to Kaggle 08:59 as `s6e11-pr49` (arms `_raw/_nols/_ens1` on GPU 0, `_lr2/_wide` on GPU 1).

**PR-50 (11-26 09:02, before the number): TabM trained to fixed length.** The RealMLP lesson (a member trained past its ES
point differs in kind) applied to the other MLP family. pytabkit TabM_D (k 32, 3×512, pwl 48 bins, bs 1024, lr 2e-3), raw
24 columns, 5-fold community split, **last epoch kept** (pytabkit's best-on-val restore patched out → no scored-fold epoch
selection), arms ep 2 / 6 / 20, seed 100 (Kaggle `s6e11-tabm-ep`). Public TabMs (kiza .946, yekenot .949, weni) priced null,
but all were early-stopped. **Bar:** any arm on v15_nz ≥ +0.0001 (`POOL_CACHE=results/pool_lab_v15.npz pool_add_nz.py`),
or as a replacement of mlp4 on v13b_nz ≥ +0.0001. Expectation: ep2/6 ≈ public TabM (absorbed), ep20 overfit like RealMLP ep8.
Prior 8%.
| 11-26 09:03 | PR-47 ep5 on v15_nz | **−0.000028** | FAIL confirmed on both bases |

**PR-51 (11-26 09:04, before the number): trees on a ranking objective.** Every base member so far minimises log loss,
which weights rows by their gradient p−y and so concentrates on the confident regions; AUC weights every positive-negative
pair equally. XGBoost `rank:pairwise` with one query group = all fold-train rows (`src/rank_trees.py`, raw 24 columns,
d3 lr .05 3000 rounds, 8 pairs/row, no early stopping; arm d6 if d3 shows anything). The S7-3 pairwise *stacker* failed
(it reweights fixed members); a pairwise *base learner* builds different splits. **Bar:** on v15_nz ≥ +0.0001. Expectation:
solo ≈ XGB d3 log-loss (.947), pool ≈ 0 (absorbed). Prior 6%.
| 11-26 09:45 | **PR-49 RealMLP axes at ep4** (Kaggle 2×T4, 29 min; `ext/own_pr49`; OOF raw .94430 / nols .94422 / ens1 .93774 / lr2 .94950 / wide .94261) | on v15_nz: ens1 −0.000047, lr2 −0.000023, nols −0.000017, raw −0.000027, wide −0.000032, all −0.000056; on v13b_nz (replacement read, ep4 s100 +0.000058, mlp4 +0.000069): +0.000017 / +0.000023 / +0.000032 / +0.000005 / +0.000030 | **FAIL** on both bars: every axis moves the member back toward what the pool holds (lr ×2 = more fitting → .9495 solo, absorbed). The RealMLP ep4 kind is saturated by one member; axis closed |

**PR-52 (11-26 10:05, before the number): exact-value CatBoost, length sweep.** PR-49's `_raw` arm says the RealMLP's paying
part comes from its exact-value (int/cents) category embeddings overfit at ep4. CatBoost's ordered target statistics are the
other estimator that reads every field as an exact-value category, and no own CatBoost was ever built (dariushafshar's
early-stopped exact-value CatBoost .94659 priced null). Kaggle `s6e11-cat-ev`: all 24 fields as string categoricals + raw
numerics, depth 6, lr .05, max_ctr_complexity 1, GPU, **no early stopping**, one fit per fold read at 500 / 1500 / 3000 /
6000 trees (fixed in advance, no selection on the fold). **Bar:** any read on v15_nz ≥ +0.0001. Expectation: solo ≈ .946,
pool 0 (TE trees already hold per-value statistics). Prior 6%.
| 11-26 10:08 | **PR-51 XGB rank:pairwise d3** (raw, 3000 rounds, random query groups of 2,000 rows: one 560k-row group runs single-threaded; `ext/own_rank_pair_d3`) | OOF **0.94219** (folds .93890/.94456/.94691/.94267/.93820), maxcorr .961 | on v15_nz **−0.000017** → **FAIL**; d6 arm not run. A ranking objective changes the trees' errors (corr .96) but not toward anything the pool lacks; with S7-3 (pairwise stacker) the AUC-surrogate axis is closed |
| 11-26 10:12 | **where mlp4's +0.00007 lives** (v15_nz vs v13b_nz OOF, per-positive fraction of negatives ranked below) | bottom-quintile positives (pool rank < .939): **+0.00034 each**; the other 4 quintiles ≈ 0; on the negative side the gain is the top decile pushed down (26.8 of 49 units). Inside the low region (648k rows, 2,338 pos) AUC pool .857 / mlp4 .829 / raw LGBM .824; (mlp4 − pool) rank disagreement explained by mrs .16, velocity .14, merchant_category .12, txn_count .10 (gain shares) | the RealMLP pays only on the "ordinary-looking" fifth of the frauds, through a different response shape along the main drivers, not exact-value memorisation. A low-region specialist would start below the pool (.824 < .857) → not built. Lever direction for the remaining days: members with different *shape functions* on the top drivers (smooth MLPs, splines), priced in the pool |

**S16-1 (11-26 10:14, before the number): up-weight the low-consensus region in the meta fit.** The diagnostic above puts the
last real gain in the bottom fifth of the positives; the LR's log loss is dominated by the confident region. Weights
w = 1 + λ·1[label-free consensus (mean member rank-logit) below the 85th percentile] in the nz meta fit (v15 cache, same
nested splits 7/13/99, zones floored), λ ∈ {0 (must reproduce .952852), 1, 3}. The opposite move (fit only above a quantile)
lost 11-20. **Bar:** ≥ +0.00008 over λ=0. Expectation: ≈ 0 (class weighting lost −0.00005…−0.00028 on 11-05). Prior 5%.
| 11-26 10:17 | **S16-1 low-region weighted meta** (`src/meta_weight.py`, v15 cache) | λ 0 **0.952852** (reproduces v15_nz) / λ 1 0.952825 / λ 3 0.952735 | **FAIL**, monotone: the LR log loss already weights the regions right; with 11-05's class weights and 11-20's focused fit, meta reweighting is closed in every direction |
| 11-26 10:47 | **PR-50 TabM fixed length** (Kaggle, last epoch kept; `ext/own_tabm`; ep2 1.9 / ep6 5.1 / ep20 17.3 min per fold on a T4) | OOF ep2 **.94586** / ep6 **.94607** / ep20 **.94213** (maxcorr .988/.984/.950) | on v15_nz −0.000022 / −0.000013 / −0.000029 (all −0.000027); on v13b_nz −0.000023 / −0.000023 / −0.000005 → **FAIL**. Overfitting TabM (ep20) decorrelates it like RealMLP ep4 (maxcorr .95 vs .895) but adds nothing: the mlp4 effect is RealMLP-specific (its PLR embeddings / schedule), not "any MLP past its ES point" |
| 11-26 10:52 | **PR-52 exact-value CatBoost** (Kaggle GPU, 2 min/fold for 6000 trees; `ext/own_catev`) | OOF n500 .94466 / n1500 .94611 / n3000 **.94616** / n6000 .94468 (maxcorr .975-.985) | on v15_nz −0.000011 / −0.000005 / +0.000002 / +0.000000 (all −0.000008) → **FAIL**. Ordered-TS exact-value statistics are the TE trees' kind; length does not change that |

**PR-53 (11-26 11:00, before the number): the other RTDL MLPs at fixed length, RealMLP's inputs.** mlp4's gain is RealMLP-
specific (TabM ep2-20 null); RealMLP = an MLP with PLR numeric embeddings + its schedule. Kaggle `s6e11-plr-ep`: pytabkit
MLP-PLR (128-256-128, PLR embeddings, adamw 1e-3, bs 512) at ep 4 and 8, and FT-Transformer (d 96, 3 layers, lr 1e-4) at ep 4,
on exactly the PR-46 inputs (raw + int/cents categories + quantile bins + 2 TE'd crosses), last epoch kept (no checkpoint
restore), 5-fold community split, seed 100. **Bar:** any arm on v15_nz ≥ +0.0001. Expectation: MLP-PLR ≈ RealMLP's kind →
saturated by mlp4 (≈ 0); FTT a new architecture class, unknown. Prior 7%.
| 11-26 12:18 | **PR-53 MLP-PLR / FT-Transformer** (Kaggle, RealMLP inputs, last epoch; `ext/own_plr`; v1 failed on a missing `skorch`, v2 pins skorch 1.4.0) | OOF plr ep4 .94142 (1.1 min/fold) / plr ep8 .91992 / **ftt ep4 .94286** (folds .9452/.9449/.9496/.9466/.9390, 3.8 min/fold), **maxcorr ftt .853** (the most decorrelated member seen), plr .935 | on v15_nz ftt **−0.000039**, plr4 −0.000046 → **FAIL**. FTT's fold scales drift (mean fold .9450 vs pooled .9429): within-fold ranks lift it to .94504 solo, pool −0.000015 (plr −0.000028) → still FAIL |

**PR-54 (11-26 12:19, before the number): FT-Transformer trained longer.** PR-53's FTT (lr 1e-4) is the most decorrelated
member yet at .945 solo after only 4 epochs; the one member kind that ever paid was "different *and* strong". Same job,
FTT at ep 10 (GPU 0) and ep 16 (GPU 1), last epoch kept, priced raw and within-fold ranked. **Bar:** either arm on v15_nz
≥ +0.0001. Expectation: solo .947-.949, maxcorr .87-.90, pool +0…+0.00003. Prior 8%.
- 11-26 12:21 TabR (pytabkit `TabR_S_D`) dropped before registration: its categorical preprocessing fails under sklearn 1.8
  (imputer returns 0 columns), and retrieval is the kNN kind that was absorbed (11-05, +0.000007).
| 11-26 13:33 | **PR-54 FTT ep10 / ep16** (Kaggle, 8.3 / 13.5 min per fold; `ext/own_ftt`) | OOF **.91206 / .88492** (ep4 .94286) | **FAIL**: the FTT overfits fast past ep4 (lr 1e-4, no ES); its useful point is ≤ ep4, which priced −0.000039 / −0.000015. FTT axis closed |
| 11-26 13:35 | v15 stacker C sweep (nz fit + floor) | C .005 .952814 / .01 **.952852** / .02 .952852 / .03 .952833 | flat → C .01 stays |
| 11-26 13:39 | **finals test-side audit of pool_v15** (corr(member, consensus) test − OOF over all 187 member columns) | worst −0.0012 (median +0.0021, fold-averaged test files are smoother); mlp4 (w +0.165) .929 → .947 | no broken or misaligned test file among the members added since the 11-06 v7 audit → v15_nz is safe as final #1 |

**S16-2 (11-26 13:40, before the number): region interaction for the RealMLP member.** mlp4 pays only on the low-consensus
fifth of the positives; the stacker gives it one global weight. Add 1 column mlp4·1[consensus < q] (q .85 / .94, label-free
consensus = mean member rank-logit) and the indicator itself to the v15 nz stack. **Bar:** ≥ +0.00008. Expectation: the
two-region stacker lost (11-20), one column is lighter; ≈ 0. Prior 3%.
| 11-26 13:45 | **S16-2 mlp4 × low-region column** (v15 nz stack + interaction + indicator) | q .85 **0.952721** / q .94 0.952754 (base .952852) | **FAIL** (−0.0001): a region-specific weight is variance, as the two-region stacker was |

**PR-55 (11-26 21:31, before the number): 10-fold RealMLP ep4.** The one kind that paid (RealMLP ep4, +0.00006-0.00007 on
v13b_nz, saturated by one member), refit as a 10-fold leg: each model sees 90% of the positives (+12.5%; the task is
positive-limited, PR-43 gave the LM +0.00025 solo this way). Kaggle `s6e11-rmlp10f`: PR-46 job with StratifiedKFold(10, 42),
test = mean of 10, model seeds 100 (GPU 0) and 101 (GPU 1). **Bar:** as a *replacement* for mlp4 (v13b_nz + it) ≥ +0.0001,
or on v15_nz ≥ +0.0001 (one seed or the two together). Expectation: solo +0.0002, replacement ≈ +0.00008, on v15 ≈ 0. Prior 8%.

### 11-26 hand-off (21:35)
- **No new best; nothing to submit.** Finals stay **pool_v15_nz (#1, OOF 0.952852) + pool_v14d_nz (#2, 0.952792)**, both on the
  board. ⚠️ The user must select both **manually** on Kaggle before 11-30 23:59 UTC (auto-select = best public = unreliable).
- Closed today (all pre-registered): PR-47 ep5, PR-49 RealMLP axes, PR-50 TabM ep2/6/20, PR-51 rank:pairwise trees, PR-52
  exact-value CatBoost, PR-53 MLP-PLR/FTT, PR-54 FTT ep10/16, S16-1 low-region weighted meta, S16-2 mlp4 × region column,
  v15 C sweep, harvest 52. Clean: v15 test-side audit.
- Measured fact: mlp4's whole gain sits on the bottom-quintile ("ordinary-looking") positives, via a different response shape
  along mrs/velocity/merchant_category; one RealMLP ep4 member saturates it. The most decorrelated member ever built (FTT ep4,
  maxcorr .853) adds nothing → the pool is at the shared-estimation-error frontier (SIM-2).
- All GPU work ran on Kaggle (no local crash today). Kaggle quota used this week ≈ 4 h (resets Sat 11-28).
- **In flight:** Kaggle `s6e11-rmlp10f` (PR-55, pushed 21:31, ~1 h). **RESUME:**
  `kaggle kernels output alessandrosanvito/s6e11-rmlp10f -p ext/own_rmlp10f`, then
  `POOL_CACHE=results/pool_lab_v15.npz NZ_BASE=0.952852 OMP_NUM_THREADS=4 python src/pool_add_nz.py ext/own_rmlp10f --each`
  and the replacement read `NZ_BASE=0.952783 OMP_NUM_THREADS=4 python src/pool_add_nz.py ext/own_rmlp10f --each` (mlp4 there:
  +0.000069). Bar in PR-55. If it passes on v15: build pool_v16 = v15 cache + the member with `src/pool_zone_final.py`, and
  submit only at ≥ +0.00005 over v15_nz with paired bootstrap P > .95.

## Day 17 (2026-11-27)
- Session 17:34 → 22:00 (user: "until 10pm, goal is winning"; keep load low, PC cuts). LB top 0.97051 (probing).
- Harvest 53 (`nb/ko53`, 9 kernels 11-27): tudorbeloiu 124-model stack (.95245), sameershaikh wide pooled stack (.95263, banks
  all already pooled), evgendvorkin wide LM stack (.952642), seed/fold-averaging study, missed-frauds / higher-AUC essays,
  avazaku **"distance to fraud support"** (soft, bounded penalty below the min fraud mrs per velocity band, all and
  clean-flag strata; their own 5-fold check +0.000023). No new community-fold OOF bank → null for pooling.

**S17-1 (11-27 17:55, before the number): soft distance-to-support penalty on v15_nz.** Our hard-floor generalisations
(Pareto fronts, tails) lost because empirical edges sit on held-out positives; a *bounded* penalty does not move the
region to the bottom, so a held-out positive costs less. On the v15_nz OOF (Z1+Z3 already floored), per fold of
`fold_assignment` seeds 42/7/13: frontier from the training folds' positives (min mrs per velocity ≤ c band, c = 2..14,
bands with ≥ 20 positives, all + clean strata), score = logit(p) − s·tanh(d/τ) on val rows, arms s ∈ {0.25, 0.5, 1, 2},
τ ∈ {2, 5}. **Bar:** one arm ≥ +0.00005 on all three fold seeds (the finals-change bar). Expectation: +0…+0.00002
(their measured +0.000023, below our bar). Prior 10%.
| 11-27 18:05 | **S17-1 soft support penalty** (`src/support_soft.py`, v15_nz OOF, frontier refit per fold, 3 fold seeds) | 32.7-37.7k rows with d > 0 holding 6-7 positives; every arm ≤ 0 (s .25: −0.000000/−0.000004/−0.000008 … s 2 τ 2: −0.00002/−0.00006/−0.00009) | **FAIL**: outside Z1/Z3 the pool already ranks the below-support rows as low as their (nonzero) fraud rate allows; soft or hard, support edges beyond Z1/Z3 are closed |

**S17-2 (11-27 18:10, before the number): smooth GA²M member.** mlp4's gain is a different *smooth* response shape along
mrs / velocity / txn_count on the low-consensus positives (11-26 diagnostic). No pairwise smooth member was ever priced
in the pool (day-1 1-D quantile splines: stack weight ≈ 0 before the pool existed; EBM = piecewise-constant pairs).
`src/ga2m_leg.py`: L2 LR on cubic B-splines (10 quantile knots) of all 13 numerics (log for the 4 skewed), tensor
products (6 knots) of all 6 pairs of {mrs, velocity, txn_count, amount}, one-hot categoricals/flags; 5-fold community
split; arms C 0.05 / 0.5. **Bar:** either arm on v15_nz ≥ +0.0001 (`pool_add_nz`). Expectation: solo ≈ .944, pool 0.
Prior 4%.
| 11-27 18:20 | **PR-55 10-fold RealMLP ep4** (Kaggle, 2.4 min/fold; `ext/own_rmlp10f`; both GPUs ran seed 100 — the s101 arg was not applied, GPU nondeterminism only) | OOF **.94635 / .94615** (5-fold own ep4 .94406: +0.0022 solo), maxcorr .980 | on v15_nz **−0.000016 / −0.000017** → FAIL on v15 (replacement read on v13b pending) |

**S17-3 (11-27 18:22, before the number): member-dispersion meta features.** The LR stacker sees each member linearly; the
per-row *disagreement* among members (std of standardized rank-logits; and std × mean consensus) is not a linear function
of them and was never given to the pool stacker (S12-1 was within one LM's orders; S16-2 a region gate on one member).
`src/meta_disp.py`, v15 cache, nz fit + floor, nested seeds 7/13/99. **Bar:** ≥ +0.00008 over base (.952852).
Expectation: ≈ 0 (S16-2: interaction columns are variance). Prior 3%.
| 11-27 17:51 | PR-55 replacement read (v13b_nz + the 10-fold member, base .952783) | **+0.000044 / +0.000049** (mlp4 there +0.000069) | **FAIL** on both bars: +12.5% positives make the RealMLP stronger (+.0022 solo) *and* more like the pool (maxcorr .98); the weak 5-fold ep4 member is the one that pays. 10-fold refits closed for LM (PR-43) and RealMLP |
| 11-27 17:50 | S17-2 GA²M leg (`ext/own_ga2m`, 573 spline / tensor / one-hot columns, 45-90 s/fold) | OOF **C .05 .94408** / C .5 .94386 | pricing on v15_nz → |

**S17-4 (11-27 17:55, before the number): piecewise-linear trees.** Same "different shape function" rationale as S17-2,
from the tree side: LightGBM `linear_tree` (a ridge fit inside every leaf, linear_lambda 1) gives continuous slopes along
mrs / velocity where every pool tree is a step function. `src/linear_trees.py`, raw columns, arms `lt_l8` (8 leaves, lr .03,
1200 rounds) and `lt_l4` (4 leaves, lr .05, 1500), fixed rounds, 5-fold community split. **Bar:** either arm on v15_nz
≥ +0.0001. Expectation: solo ≈ .946, pool 0. Prior 4%.
| 11-27 17:58 | **S17-2 GA²M** priced on v15_nz (maxcorr .968 / .960) | C .05 **−0.000029** / C .5 −0.000016 / both −0.000024 | **FAIL**: smooth pairwise shapes on the top drivers are already in the pool (the mlp4 shape is not "smooth" as such). PR-55 both members on v13b together +0.000048 (FAIL stands) |
- Correction to the PR-55 row: the GPU-1 arm passed `OVR={"random_state": 101}`, which *does* override the model seed
  (only the file name and TargetEncoder seed stayed 100) → the two 10-fold members are seeds 100 and 101.

**S17-5 (11-27 18:10, before the number): RealMLP ep4 on negative-subsampled folds.** The only member kind that paid is a
weak, decorrelated RealMLP (5-fold ep4: solo .944, maxcorr .939); stronger variants (10-fold, lr ×2, 8-seed ep2) are absorbed.
Keeping all positives and a random 25% / 50% of the negatives in each training fold changes the loss's weighting of the
low-risk region (the bottom-quintile positives where mlp4's gain lives) and weakens the member in a different direction.
Kaggle `s6e11-rmlp-neg` (PR-46 job, 5-fold community split, seed 100, ep4, last epoch). **Bar:** either arm on v15_nz
≥ +0.0001, or as an mlp4 replacement on v13b_nz ≥ +0.0001. Expectation: solo .940-.943, pool ≈ 0. Prior 5%.
| 11-27 18:05 | **S17-3 member-dispersion meta features** (`src/meta_disp.py`; corr(sd, consensus) −.56) | base .952852 / +sd .952831 / +sd, sd×mean .952837 / log sd .952824 | **FAIL**: member disagreement carries no label information beyond the linear combination; meta nonlinearity closed again (GBDT meta, two-region, region gate, dispersion) |
| 11-27 18:12 | **S17-4 linear trees** (`ext/own_lintree`, ~45 s/fold) | OOF lt_l8 **.94693** / lt_l4 **.94742**, maxcorr .991 / .993 | on v15_nz lt_l8 −0.000001 / lt_l4 −0.000024 / both −0.000006 → **FAIL**: leaf-linear slopes do not change what the trees rank (corr .99); shape-function axis closed from both sides (GA²M, linear trees) |

**S17-6 (11-27 18:16, before the number): monotone-constrained trees.** "Weak and different" from the bias side: XGBoost
with a monotone constraint (sign of the training fold's Spearman, |ρ| > .01) on every numeric and flag column, so the low-
risk region cannot fit the non-monotone wiggles a few positives leave (the bottom-quintile positives are where the last
gain sat). `src/mono_trees.py`, raw columns, arms d4 (lr .05, 1500) and d2 (lr .1, 2000), fixed rounds, community split.
**Bar:** either arm on v15_nz ≥ +0.0001. Expectation: solo .944-.946, pool 0. Prior 4%.

**PR-56 (11-27 18:25, before the number): under-trained compact LM leg** (weekend-plan item 4, never run because of the
11-23..25 cuts). Lesson of the day: the weak, early-stopped-by-length RealMLP paid where every stronger variant was absorbed.
The LM analogue: PR-34's compact label-first distilgpt2 at **2 epochs** (lr 2e-4, no EMA, K=2 val/test), 5-fold community
split (Kaggle `s6e11-clm-ep2`, ~2 h). The LM epoch trend at pool level was read only at ep5-ep20 on v7 (11-07: ep5 +0.000005
best). **Bar:** on v15_nz ≥ +0.0001. Expectation: solo ≈ .946, pool +0…+0.00003. Prior 5%.
| 11-27 18:24 | **S17-5 RealMLP ep4 on negative-subsampled folds** (Kaggle, `ext/own_rmlpneg`) | OOF neg25 **.93130** (maxcorr **.840**) / neg50 .93370 (.923) | on v15_nz −0.000031 / −0.000033; replacement on v13b_nz +0.000015 / +0.000006 → **FAIL**. Decorrelation alone again buys nothing (with FTT .853, digit-token .909): mlp4's paying part needs the full negative set |

**PR-57 (11-27 18:30, before the number): RealMLP ep4, the two capacity axes PR-49 left out.** `_narrow` hidden [128,64,32]
(weaker, smoother) and `_ens32` n_ens 32 (Deotte's recipe: 32 internal members). Kaggle `s6e11-rmlp-nar`, PR-46 job, 5-fold
community split, seed 100. **Bar:** either arm on v15_nz ≥ +0.0001, or as an mlp4 replacement on v13b_nz ≥ +0.0001.
Expectation: `_ens32` ≈ more averaging → absorbed; `_narrow` ±0.00003. Prior 4%.
| 11-27 18:40 | **S17-6 monotone-constrained XGB** (`ext/own_mono`, 14 constrained columns) | OOF d4 **.94262** / d2 **.94356** (maxcorr .973) | on v15_nz −0.000015 / −0.000009 → **FAIL**: imposing monotone shapes removes nothing the stacker over-trusts |

**S17-7 (11-27 18:45, before the number): elastic-net stacker.** Never tried: every stacker so far is L2 (free, non-negative,
clustered, pruned). 187 correlated rank-logit members; an L1 part could drop the long tail whose weights are noise.
`src/meta_enet.py`: saga on standardized columns, v15 cache, nz fit + floor, nested 7/13/99; arms (C, l1_ratio) = (.01, 0)
= the scaled-input L2 anchor, (.01, .5), (.002, .5). **Bar:** an L1 arm ≥ +0.00005 over the *anchor* and over .952852.
Expectation: −0.00005…0 (L2 suits correlated members; pruning lost on 11-07). Prior 4%.
| 11-27 19:10 | **PR-57 RealMLP ep4 narrow / ens32** (Kaggle, `ext/own_rmlpnar`) | OOF narrow **.94676** (maxcorr .983) / ens32 **.94488** (.993) | on v15_nz narrow −0.000037 / ens32 −0.000014 / both −0.000026 → FAIL on v15 (replacement read below) |
| 11-27 20:15 | **S17-7 elastic-net stacker** (saga, standardized, ~35 min per arm) | anchor L2 (C .01, l1r 0) **.952776** (lbfgs unscaled .952852) / l1r .5 C .01 **.952266** (≈45 nonzero of 187) / C .002 .952265 (≈22 nonzero) | **FAIL** by −0.0005: the long tail of small L2 weights is real signal (as the 11-06 non-negative and 11-07 clustered stackers said); the stacker family is closed at L2 |
| 11-27 20:30 | PR-57 replacement read (v13b_nz + member, mlp4 +0.000069) | ens32 +0.000030 / narrow +0.000043 / both +0.000038 | **FAIL** on both bars. Every own RealMLP ep4 variant (10 so far) lands at +0.00003…+0.00006 as a replacement and ≤ 0 on v15: megayak's mlp4 is the best of its kind and its kind holds one member |
| 11-27 20:30 | **PR-56 under-trained compact LM ep2** (Kaggle `s6e11-clm-ep2`, 2 h; `ext/own_ep2`) | OOF **.94786** (folds .94613/.94850/.95313/.94770/.94388; ep10 EMA .95013) | on v15_nz **−0.000027** → **FAIL**: the "weak by length" effect is RealMLP-specific; the LM epoch axis is closed at pool level from ep2 to ep20 |

### 11-27 hand-off (20:35)
- **No new best; nothing to submit.** Finals stay **pool_v15_nz (#1, OOF 0.952852) + pool_v14d_nz (#2, 0.952792)**, both on the
  board. ⚠️ The user must select both **manually** on Kaggle before **11-30 23:59 UTC** (auto-select = best public = unreliable).
- Closed today (all pre-registered, all FAIL): PR-55 10-fold RealMLP (seeds 100/101), S17-1 soft support penalty, S17-2 GA²M,
  S17-3 member-dispersion meta, S17-4 linear trees, S17-5 negative-subsampled RealMLP, S17-6 monotone XGB, PR-57 RealMLP
  narrow/ens32, S17-7 elastic-net stacker, PR-56 LM ep2. Harvest 53: no new community-fold bank.
- Measured pattern (10 own RealMLP ep4 variants): +0.00003…+0.00006 as an mlp4 replacement on v13b, ≤ 0 on v15. Decorrelation
  down to maxcorr .84 buys nothing; strength buys nothing. Shape-function members (GA²M, linear trees, monotone trees) are
  absorbed. Every stacker variant (L1, dispersion, region, weights) ≤ L2 C .01.
- Load note: ≤ 2 concurrent 4-thread CPU jobs + all GPU on Kaggle → no cut today. Kaggle quota resets Sat 11-28.
- Remaining days (11-28..30): finals are set; what is left untested is new information, not new members — re-harvest
  once per day for community-fold banks (price with `POOL_CACHE=results/pool_lab_v15.npz NZ_BASE=0.952852 src/pool_add_nz.py`),
  submit only at ≥ +0.00005 over v15_nz with paired bootstrap P > .95.
| 11-27 20:37 | harvest 53b (kernels since 17:35): sylvie23 v15 own shallow XGB/LGB (seed-42 5-fold, `ext/ko53b_conv`, .9505, maxcorr .997); aikoog / alexalvord / sylvie23 v17 = no OOF files | — | on v15_nz −0.000030 / −0.000028 / both −0.000005 → null |

**PR-58 (11-27 20:45, before the number): RealMLP ep4 + the original rows.** Lesson 16 (use the original data in every model)
was applied to trees only (11-01: +orig rows hurt XGB d2 by −0.00014) and to the LM (pre-fit, noise); never to the one member
kind that pays. The 20k original rows (339 positives, not generator samples) are appended to every training fold, ×1 (GPU 0)
and ×3 (GPU 1); OOF and folds on the synthetic rows only. Kaggle `s6e11-rmlp-orig`, PR-46 job, seed 100, ep4. **Bar:** either
arm on v15_nz ≥ +0.0001, or as an mlp4 replacement on v13b_nz ≥ +0.0001. Expectation: ±0.00003 (orig rows are 3.6% more
positives from a different distribution). Prior 4%.
| 11-27 21:00 | **PR-58 RealMLP ep4 + original rows** (Kaggle, `ext/own_rmlporig`, 6 min) | OOF orig×1 **.94381** / orig×3 .94098 (own ep4 without: .94406) | on v15_nz −0.000032 / −0.000026; replacement on v13b_nz +0.000033 / −0.000013 → **FAIL**: the original rows make the member slightly worse, not different; lesson 16 does not pay here for any family |

**S17-8 (11-27 21:02, before the number): one averaged own-RealMLP-ep4 member.** Seven own ep4 variants each land at
+0.00003…+0.00006 as an mlp4 replacement. Their mean rank-logit (own 5-fold s100, narrow, ens32, 10-fold s100/s101,
orig×1, nols) as *one* column, priced on v15_nz and as a replacement on v13b_nz. Variance reduction by construction
(lesson 1: dead at breadth), registered only because the replacement read is cheap. **Bar:** v15_nz ≥ +0.0001 or v13b_nz
replacement ≥ +0.0001. Expectation: replacement ≈ +0.00006, v15 ≈ 0. Prior 3%.
| 11-27 21:07 | **S17-8 averaged own RealMLP ep4** (7 variants, mean rank-logit; `ext/own_rmlpavg7`, OOF .94631) | on v15_nz **−0.000034** (maxcorr .993 with mlp4); replacement on v13b_nz **+0.000053** (mlp4 +0.000069) | **FAIL**: averaging our variants converges on mlp4's own kind and stays below it. The RealMLP-ep4 axis is closed on every route (single, axes, 10-fold, data, averaging) |
- 21:10 end of Day 17 session: 12 pre-registered arms today (PR-55..58, S17-1..8), all FAIL; finals unchanged (v15_nz + v14d_nz).

**PR-59 (11-27 21:15, before the number): exact-value CatBoost read short.** PR-52 read 500-6000 trees (all ≈ 0); "weak by
length" is the one pattern that ever paid (RealMLP ep4). Same job, reads at 100 / 200 / 300 trees (lr .05; Kaggle
`s6e11-cat-short`). **Bar:** any read on v15_nz ≥ +0.0001. Expectation: solo .935-.942, pool ≤ 0. Prior 2%.
| 11-27 21:18 | **PR-59 exact-value CatBoost short** (`ext/own_catshort`) | OOF n100 .93980 / n200 .94267 / n300 .94367 | on v15_nz −0.000019 / −0.000014 / −0.000020 → **FAIL**: weak-by-length does not transfer to CatBoost either |
- Day 17 total: 13 pre-registered arms, all FAIL. Finals unchanged: **pool_v15_nz (#1) + pool_v14d_nz (#2)** — select manually.

## Day 18 (2026-11-28)
- Session 09:17 → 22:00 (user: "until 10pm, goal is winning"; keep load low). PC had rebooted overnight (up 13 min at start).
  LB top 0.97051 (probing). Kaggle GPU quota reset today.
- Harvest 54 (`ext/ko54`, 10 kernels since 11-27 20:37): rishabhbhartiya TE+GLM-b own OOF (glm / glm_boost / lgb3), sylvie23 v18
  GLM-as-feature OOF, mikhailnaumov XGB npy; duypruoi RF/MLP/LGBM, debshibaditya, inderpsingh = no files. → `ext/ko54_conv`.

**S18-1 (11-28 09:25, before the number): bagged deep-tree member.** Every tree in the pool is boosted. A RandomForest /
ExtraTrees member (deep trees grown independently, then averaged; leaf frequencies, not additive margins) is an estimator
class that was never built or harvested on community folds. `src/forest_leg.py`, raw columns one-hot, 300 trees, arms rf_l50
(min leaf 50, mtry .33), et_l50 (ExtraTrees, leaf 50, mtry .5), rf_l200; CPU 4 threads. **Bar:** any arm on v15_nz ≥ +0.0001
(`POOL_CACHE=results/pool_lab_v15.npz NZ_BASE=0.952852 src/pool_add_nz.py`). Expectation: solo .935-.942, pool ≤ +0.00002. Prior 3%.

**S18-2 (11-28 09:30, before the number): TabICL zero-shot.** The ICL foundation-model class that was never priced (TabPFN-3/3.5
fold-1 −0.00005, Kumo absorbed). Kaggle `s6e11-tabicl`, context = all fold-train positives + 90k random negatives, raw 24
columns, n_estimators 4, 5-fold community split, test = mean of folds 1-2. **Bar:** on v15_nz ≥ +0.0001. Expectation: solo
.940-.946, pool ≤ 0. Prior 3%.

**S18-3 (11-28 09:50, before the number): swap-noise DAE representation member.** Label-free DAE (3×512 ReLU, swap noise,
20 epochs) on all 1M train+test rows (rank-gauss numerics + one-hot), frozen; head MLP 1536-256-1, 4 epochs, last epoch, per
fold of the community split. Never built in s6e11; a representation learnt from the joint x density, not from y. Kaggle
`s6e11-dae`, arms noise .15 / .30. **Bar:** either arm on v15_nz ≥ +0.0001. Expectation: solo .935-.944, pool ≤ +0.00002.
Prior 3%.
| 11-28 09:45 | harvest 54 priced on v15_nz (`ext/ko54_conv`; rishabh glm .94513 / glm_boost .94878 / lgb3 .94875, sylvie18 .95042; mikhail XGB filtered) | −0.000009 / −0.000029 / −0.000014 / −0.000013, together −0.000022 | null |
| 11-28 10:02 | **S18-1 rf_l50** (`ext/own_forest`, 300 trees, ~8 min/fold at 4 threads) | OOF **.93536** (folds .93343/.93704/.94110/.93580/.92971), maxcorr **.869** | on v15_nz **−0.000018** → FAIL (et_l50, rf_l200 still running): decorrelated like FTT/neg25, and like them adds nothing |
| 11-28 10:40 | **S18-1 et_l50** (ExtraTrees, ~12.5 min/fold) | OOF **.93534** | on v15_nz **−0.000015** → FAIL |
| 11-28 10:42 | S18-2 TabICL raw (tabicl 2.2.0, Kaggle T4×2; 15 min/fold val, +31 min test per fold) | OOF **.94491** (folds .94292/.94646/.94990/.94494/.94051), test = mean of folds 1-2 | pricing on v15_nz → |
| 11-28 10:50 | **S18-1 rf_l200** | OOF **.93420** | on v15_nz **−0.000002** → FAIL. All three forest arms ≤ 0: bagged deep trees are absorbed; S18-1 closed |
| 11-28 10:44 | **S18-2 TabICL** priced on v15_nz | **−0.000017** | **FAIL**: the best zero-shot TFM read so far (.9449 solo) is absorbed like TabPFN-3/3.5 and Kumo; TFM class closed |
| 11-28 10:46 | mirror of the zero-fraud zones: **fraud-only support** (exact values with 0 negatives; numeric tails beyond the negatives' range; flag × cvv × disputes patterns with 0 negatives) | exact values: 2 + 4 values, 5 + 8 positives (chance); tails: 1 positive above the negatives' max velocity; 46 all-fraud flag patterns (185 rows) already ranked ≥ .994 by v15_nz | nothing to lift: the negative branch has no visible truncation holes, and the pool already tops the all-fraud patterns |

**S18-4 (11-28 10:48, before the number): RBF kernel member.** Nystroem RBF features (2000 components, median-heuristic gamma
×1 / ×3) of rank-gauss numerics + one-hot, L2 LR (C .1), community split (`src/kernel_leg.py`). A kernel smoother is a class
never built here. **Bar:** either arm on v15_nz ≥ +0.0001. Expectation: solo .93-.94, pool ≤ 0. Prior 2%.
| 11-28 10:53 | **S18-4 RBF kernel** (Nystroem 2000 + LR) | rbf_g1 OOF **.926** (folds .9262/.9264/.9282/.9267/.9190); g3 stopped after .9223/.9121 | **FAIL** at the 0.93 solo filter: a 2000-component kernel smoother is far weaker than any additive member here |
| 11-28 10:57 | harvest 55: megayak target-first LM dataset (11-23 update) — 5-fold small LM = the pooled copy (md5 equal); new **GPT-2 medium, fold 0 only** (`ext/ds55/megalm`) | fold-0 solo medium .94799 vs small .94851, rho .973; inside v15 on fold-0 rows (C .05, floor): +0.000016 / −0.000073 / −0.000068 (nest seeds 7/13/99) | null (as Deotte s6e10 and our 11-03 gpt2-124M: a bigger LM is not a different kind) |

**S18-5 (11-28 11:00, before the number): xRFM member.** Recursive feature machine (kernel machine with a learned AGOP
feature metric, tree-partitioned for large n; strong on 2025 tabular benchmarks). The isotropic RBF kernel (S18-4) was
weak at .926 because it weights all inputs equally, and xRFM learns the metric. Kaggle `s6e11-xrfm`, rank-gauss + one-hot,
xRFM's tuning on an inner 10% holdout of each training fold, community split. **Bar:** on v15_nz ≥ +0.0001. Expectation:
solo .940-.946, pool ≤ +0.00002. Prior 3%.
| 11-28 11:04 | **S18-3 swap-noise DAE** (Kaggle, 20-epoch DAE 0.7 min on 1M rows, head 4 epochs; `ext/own_dae`) | OOF n.15 **.93637** / n.30 **.93647** | on v15_nz −0.000027 / −0.000014 / both −0.000024 → **FAIL**: a label-free representation of the joint x density holds nothing the pool lacks (with PR-19/PR-21, the label-free axis is closed) |
| 11-28 11:38 | harvest 56 (datasets): next2060 GLM-boost ×4 + RealMLP (11-28), bizziberri digit-TE trees/GLM ×6 (11-24), dimitriostsiakoulias 16 members (11-27; `ext/ds56_conv`, `ext/ds56_dim`), 26 new after dedup | m055 RealMLP (.94911, **maxcorr .945**, the mlp4 profile) alone **−0.000014**; dimitrios group −0.000035; next2060 + bizziberri group −0.000018; all 26 −0.000029 | null: even an mlp4-profile RealMLP from another author adds nothing on v15 |

**S18-6 (11-28 11:45, before the number): class-conditional Gaussian-copula member.** A structured generative model between
naive Bayes (absorbed, 11-05) and the LM: NB marginals (64 quantile bins / category values) + a per-class Gaussian copula on
the normal scores of numerics and flags (shrinkage .1 / .3), score = log P(x|1) − log P(x|0) + prior (`src/copula_leg.py`).
**Bar:** either arm on v15_nz ≥ +0.0001. Expectation: solo .935-.942, pool ≤ 0. Prior 2%.
| 12:10 (11-28) | **S18-6 Gaussian-copula generative** (6 s/fold) | OOF cop_s1 **.93974** / cop_s3 .93932 | on v15_nz −0.000008 / −0.000006 → **FAIL**: linear latent dependence per class is held by the pool |
- 12:13 S18-5 xRFM v1 crashed at predict (float y → regression model, no class converter; fit 24-25 min/fold on a T4). v2 pushed
  with `predict()` (regression score; AUC needs only the order). Bar unchanged.
| 12:46 (11-28) | harvest 57 (kernels 09:20-12:40): yekenot RealMLP pytabkit re-run (OOF .95036 vs pooled .94884, corr .989; `ext/ko57_conv`); kanuriviveknag JAX NN, stepadepp, areebbb/mzishran/dennis ladders = no OOF | on v15_nz **-0.000015**; as a replacement of the old yekenot column (col 116) −0.000019 | null (lesson 7: an improved leg is absorbed, even as a swap) |
| 15:22 (11-28) | harvest 58: sametsssx "own OOF members" (58 models, 11-28 13:31, community folds verified = ours; 8 distill / pseudo-label / stack members dropped → 50 in `ext/ds58_clean`) | all 50 new (min maxcorr .968: TabM token27, ResNet token TE); together on v15_nz **−0.000027** | null; xRFM v2/v3 still QUEUED on Kaggle since 12:13 (re-push did not help this time) |
- 15:49 xRFM GPU v2/v3 never left QUEUED (12:13 → 15:48; lastRunTime stays at v1 10:58) while a CPU kernel starts at once → the
  Kaggle GPU pool / quota is the block, not the code. Pushed `s6e11-xrfm-cpu` (same job on CPU, xRFM fit on all fold-train
  positives + 60k negatives, inner 10% holdout); the GPU v3 stays queued in case it starts. Bar unchanged.

### 11-28 status (16:50)
- **No new best; finals unchanged: pool_v15_nz (#1, OOF 0.952852) + pool_v14d_nz (#2).** ⚠️ The user selects both manually
  before **11-30 23:59 UTC**.
- Closed today (all FAIL/null on v15_nz): harvests 54-58 (incl. 26 + 50 community-fold dataset members and an mlp4-profile
  RealMLP), S18-1 RF/ExtraTrees, S18-2 TabICL zero-shot, S18-3 swap-noise DAE, S18-4 RBF kernel, S18-6 Gaussian copula,
  fraud-only support (mirror of the zones). Every new *class* (bagged trees, ICL foundation model, label-free representation,
  kernel smoother, structured generative) is absorbed at −0.00002…0.
- In flight: S18-5 xRFM, Kaggle `s6e11-xrfm-cpu` (running since 15:48) and GPU `s6e11-xrfm` (queued since 12:13). RESUME:
  `kaggle kernels output alessandrosanvito/s6e11-xrfm-cpu -p ext/own_xrfm_raw`, assemble `oof_f*.npy` ([idx, pred]) +
  `test_f*.npy` (mean) into `ext/own_xrfm/xrfm_{oof,test}.npy` (train/test csv are id-sorted), then
  `POOL_CACHE=results/pool_lab_v15.npz NZ_BASE=0.952852 python src/pool_add_nz.py ext/own_xrfm`.
| 17:52 (11-28) | harvest 59 (kernels 12:40-17:50): kanuriviveknag JAX NN (`ext/ko59_conv`; OOF 0.94170, maxcorr 0.91909); rishabhbafna / namanchanana / mzishran = no OOF | on v15_nz **-0.000016** | null |
| 19:56 (11-28) | harvest 60 (kernels 17:50-19:53): goutamsharma multi-paradigm vault (GLM / LGBM / CatBoost / XGB / PeriodicResNet, `ext/ko60_conv`), 5 new after the .93 filter and dedup; others = baselines and LB ladders | on v15_nz **-0.000021** | null |

### 11-28 hand-off (21:00)
- **No new best; nothing submitted today.** Finals stay **pool_v15_nz (#1, OOF 0.952852) + pool_v14d_nz (#2, 0.952792)**, both on
  the board (`submissions/pool_v15_nz.csv`, `pool_v14d_nz.csv`). ⚠️ The user selects both **manually** before **11-30 23:59 UTC**
  (auto-select = best public = unreliable).
- Day 18: 6 own pre-registered arms (S18-1..6) and harvests 54-60 (≈ 90 public members, incl. sametsssx's 58-model bank and
  dimitrios' 16), all ≤ 0 on v15_nz. Final harvest at 20:57: nothing new.
- Kaggle GPU queue stalled 12:13 → 20:02 (re-pushing did not help; CPU kernels start at once). Plan GPU work early on 11-29/30.
- S18-5 xRFM closed 21:15 (GPU run OOF .877, FAIL). `s6e11-xrfm-cpu` may still be running: ignore it (subsampled, weaker).
  Next session (11-29/30): harvest once a day for new community-fold banks only (`POOL_CACHE=results/pool_lab_v15.npz NZ_BASE=0.952852
  src/pool_add_nz.py`); submit only at ≥ +0.00005 over v15_nz with paired bootstrap P > .95.
| 21:14 (11-28) | **S18-5 xRFM** GPU v3 (xrfm 0.4.5 defaults, regression on 0/1, 23 min/fold; `ext/own_xrfm_gpu`) | OOF **.877** (folds .890/.868/.892/.859/.877) | **FAIL** at the 0.93 solo filter: the learned-metric kernel machine is far weaker than any additive member at default settings; the CPU variant (subsampled) can only be weaker → not priced. Kernel class closed (S18-4, S18-5) |
- 21:45 last harvest: no new kernels or datasets with OOF since 19:53. Session end.

## Day 19 (2026-11-29)
- Session 09:39 → 22:00 (user: "until 10pm, goal is winning"; keep load low). PC had rebooted again (up 4 min at start).
- Harvest 61 (`nb/ko61`, `ext/ko61`, 12 kernels since 11-28 19:53): mikhailnaumov XGB2_12 (md5 = the pooled copy), areebbb
  `n29_support_oof` (= avazaku's support distance, S17-1 closed), huyenah / adilshamim8 / kava1 / carlodavid / namkhanh /
  sanikamal / raj0321 / dennis / monya1 / logeshwari = no OOF files or LB ladders. mathsonchain's 11-28 write-up: their
  finals = rank mean of public wide stacks (Yash, goodpjw, Davut, Samet) + Z1/Z3, CV ≈ 0.95273-0.95277 → **v15_nz (.952852)
  is ≈ +0.00008 above the best documented honest public stack.** → null
| 09:55 (11-29) | post-blend of v15_nz OOF (rank-logit z-mean, Z1+Z3 floored) with nested public stacks: v14d_nz, goodpjw wide (.952542), sameer wide (.952608), am fortress (.952598), ko32 stack (.952347), w .1-.5 | best fortress w .2 **+0.000023**, all others ≤ +0.000003 | null (corr .984, below the +0.00005 finals bar, w picked in-sample) |
| 09:50 (11-29) | harvest 62 (datasets): monya1 "34-model LM+GBDT+NN OOF stack" (one stacked column, `ext/ds62_conv/monya34`, OOF .95180, maxcorr .991) | on v15_nz **−0.000012** | null |

**S19-1 (11-29 10:05, before the number): low-region specialist base learner.** mlp4's whole gain sits on the bottom-quintile
("ordinary-looking") positives (11-26 diagnostic); every move aimed at that region so far was a *stacker* move (S16-1 weights,
S16-2 gate, two-region, focused fit: all FAIL). A *base* learner trained only on the low region has not been built. Per outer
fold of the community split: an in-fold base LightGBM (4 leaves, 800 rounds, raw), cross-fitted on two halves of fold-train
for honest training-row scores; region R = base score < the 85th percentile of fold-train; specialist LightGBM (8 leaves,
lr .03, 1000 rounds, fixed) on the fold-train rows in R. Arms: `spec_comp` = composite ranking (R rows by specialist, the
rest above them by base), `spec_all` = specialist applied to every row. `src/region_specialist.py`, CPU 4 threads.
**Bar:** either arm on v15_nz ≥ +0.0001. Expectation: specialist AUC inside R ≈ base's, pool ≈ 0. Prior 3%.
| 10:00 (11-29) | **S19-1 low-region specialist** (`ext/own_regspec`, ~43 s/fold; R = 85% of rows holding only ~1.1k training positives) | inside R: specialist .786-.800 vs base .796-.828 on every fold; OOF spec_comp **.94465** / spec_all .93493 | on v15_nz −0.000022 / −0.000023 → **FAIL**: cutting the training set to the low region throws away the positives that shape the low-region boundary; base-learner region focus closes with the stacker routes |
| 10:50 (11-29) | harvest 63: sanikamal GBDT OOF dataset (CatBoost / LGBM tuned / untuned / XGB, .9459-.9478, maxcorr ≥ .988; `ext/ds63`); rishabhbafna digit-forensics, huypenguin LGBM = no OOF | on v15_nz **−0.000015** | null |
| 11:50 (11-29) | harvest 64 (kernels 10:45-11:47): mathsonchain write-up re-run (submission only), luthfi forensics, obiaf88, areebbb ladder (LB 0.95793), farhan, rishabhbafna = no OOF | — | null |
| 12:48 (11-29) | harvest 65: casati8 fastai fold (submission only), areebbb ladder 0.95794 | — | null |
- 12:50 user challenged "nothing found — more compute must help". Answer from the log: every compute lever was priced in the
  pool and absorbed (10-fold refits LM/RealMLP, K=16 orders, GPT-2 medium, seed averaging, TFMs, epoch sweeps; ~300 public
  members ≤ 0 since 11-20); SIM ceiling = shared estimation error of 11.7k positives. Offered: own 5-fold GPT-2-small
  Storyteller (≈30 T4-h, a seed of masa's pooled member, prior 2%) — awaiting the user's call.
| 13:45 (11-29) | harvest 66: farhan V5 re-run only (no OOF) | — | null |
| 14:45 (11-29) | harvest 67: mfundosisulu multi-seed LGBM (no output files), rishabhbafna 'beginner to SOTA' LB ladder | — | null |
| 15:45 (11-29) | harvest 68: yekenot RealMLP re-run (OOF .95039, corr **.9996** with the ko57 copy already priced −0.000015), rishabhbafna LB 0.95798 ladders, ate111 | — | null (duplicate) |
| 16:45 (11-29) | harvest 69: areebbb 'small rank shift' LB 0.95799 (LB ladder), ate111, obiaf88 re-runs | — | null |
| 17:45 (11-29) | harvest 70: dhananjayk2609 Part 3 re-run (new wide_stack .952662 / wide_mix .952667, stacks only), mzishran / dennis / ngoxuanhau ladders | post-blend with v15_nz best w .2 **+0.000012** | null (below the +0.00005 bar) |
| 18:40 (11-29) | harvest 71: kalidenaiarys public-reference blend, luthfi forensics, ate111 re-runs | — | null (no community-fold OOF) |
| 19:40 (11-29) | harvest 72: mzishran rank-correction ladder, parthsarnobat CatBoost baseline | — | null |
| 20:40 (11-29) | harvest 73: shakilanowersamrat LGBM baseline, pablodiegoo starter | — | null |
| 21:27 (11-29) | harvest 74 (final): mathsonchain re-run only | — | null |

### 11-29 hand-off (21:30)
- **No new best; nothing submitted today.** Finals stay **pool_v15_nz (#1, OOF 0.952852) + pool_v14d_nz (#2, 0.952792)**;
  files re-audited 09:45 (ids = sample order, no NaN, 15,312 zone rows floored, Spearman .9996). ⚠️ The user selects both
  **manually** before **11-30 23:59 UTC** (auto-select = best public = unreliable).
- Day 19: S19-1 low-region specialist FAIL; post-blends with 7 public nested stacks ≤ +0.000023; harvests 61-74 (≈ 60 kernels,
  3 OOF datasets) all null or duplicates. Best documented honest public stack ≈ 0.95273-0.95277 (mathsonchain), i.e. v15_nz
  ≈ +0.00008 above it; the private-split AUC sd (~4k positives) is ~10× that gap.
- GPT-2-small 5-fold Storyteller (≈30 T4-h, prior 2%) offered 12:50, not approved → lapsed (cannot finish by the deadline).
- 11-30: only a harvest for last-day community-fold banks is left; submit only at ≥ +0.00005 over v15_nz with bootstrap P > .95.

## Day 20 (2026-11-30, deadline 23:59 UTC)
- Session 08:51 → 22:00 (user: "until 10pm, goal is winning"; keep load low). Uptime 51 min at start (another reboot overnight).
- Harvest 75 (`nb/ko75`, 12 kernels 11-29 21:27 → 11-30 07:40): mzishran / mobeenfatimah rank corrections, dennis rank fusion,
  areebbb small-rank-shift (hash-matched public submissions + 0.72·delta ladder), kirikiti FE stack / kava1 / huyenah /
  josephnehrenz / logeshwari / amansharma / toshiboya / augustindinh = own-seed folds or no OOF files; no new datasets since
  11-29 09:06 → null.

**S20-1 (11-30 09:20, before the number): label-noise-robust stacker.** The meta LR is fit by plain log-loss, so the few
"ordinary-looking" positives (the low-consensus region) and the high-score negatives pull the weights hard. If part of
them are label noise from the generator (GReaT samples the label first, at temperature ~0.7), a forward-corrected
likelihood P(y=1|x) = a + (1 − a − b)·σ(w·x + c) caps their gradient. A robust stacker was never fit here (S7-3 pairwise,
S17-7 elastic net, S16-1 reweighting are different). `src/robust_stack.py`: same v15 cache, nested split (seeds 7/13/99),
non-zone fit, Z1∪Z3 floor, L2 matched to sklearn C .01; arms (a, b) ∈ {(0, .05), (0, .15), (.002, 0), (.002, .1)}.
**Bar:** any arm ≥ +0.0001 over v15_nz 0.952852 and paired bootstrap P > .95. Expectation: ≤ ±0.00002 (the log-loss LR is
already the right combiner for near-logistic signal). Prior 3%.
| 09:20 (11-30) | **S20-1 robust stacker** (`src/robust_stack.py`, scipy L-BFGS to convergence; control a=b=0 **.952807**, i.e. −0.000045 under sklearn's tol-stopped v15_nz) | (0,.05) .952807 (corr .999996 with control), (0,.15) .952803, (.002,0) .952797, (.002,.1) .952797 | **FAIL**: vs its own control −0.000004…−0.00001; capping the gradients of hard positives/negatives does nothing, so the pool has no label-noise structure to exploit. Side note: sklearn's tol-stopped LR beats the converged optimum by +0.000045 (≈1 sd; implicit early-stopping shrinkage), already inside v15_nz |

**S20-2 (11-30 09:35, before the number): spectral-truncation stacker.** S20-1's control showed the converged C .01 LR
0.000045 *below* sklearn's tol-stopped fit, i.e. stopping early helps: the meta fit overfits along low-variance directions
of the 187 near-collinear members (ridge shrinks them too little; early stopping shrinks them most). Make that explicit:
PCA of the standardized member matrix (fit on each nested training split), keep the top k components, LR (C .01 and C 1)
on them. Arms k ∈ {10, 20, 40, 80}. Same nested split / non-zone fit / floor as `pool_add_nz`. `src/spectral_stack.py`.
**Bar:** any arm ≥ +0.0001 over v15_nz 0.952852, paired bootstrap P > .95. Expectation: best arm ≈ +0.00000…+0.00004
(the S7-2 clustered stacker lost: differences between near-duplicates carry signal, which truncation also throws away).
Prior 4%.
| 09:55 (11-30) | **S20-2 spectral-truncation stacker** (`src/spectral_stack.py`, PCA on standardized members per nested split) | k 10/20/40/80 best C: .952164 / .952677 / .952765 / **.952810**; full rank k 187 (control) .952791 / .952785 | **FAIL**: monotone in k, no interior optimum; k 80 = control +0.00002, v15_nz −0.00004. The tail components carry signal (as S7-2). The tol-stop "gain" of S20-1 is not a spectral effect; leave the stacker as is |

**S20-3 (11-30 10:05, before the number): tree-augmented naive Bayes member.** A discrete class-conditional Chow-Liu tree
(TAN: one spanning tree maximising I(Xi; Xj | Y), class-specific CPTs P(xi | x_parent, y) smoothed toward P(xi | y)), on
numerics in B quantile bins + categoricals + flags; score = prior log-odds + Σ log-ratio terms. A generative model with
*nonlinear* pairwise dependence, between NB (absorbed 11-05) and the Gaussian copula (S18-6, linear latent dependence,
−0.000008). `src/tan_leg.py`, community folds, arms B 16 / 32 (α 10). **Bar:** either arm on v15_nz ≥ +0.0001.
Expectation: solo .935-.942, pool ≤ 0. Prior 2%.
| 10:15 (11-30) | **S20-3 TAN** (`src/tan_leg.py`, 4 s/fold; `ext/own_tan`) | OOF B16 **.93824** (maxcorr .930), B32 .92880 (sparser pair tables, below the .93 filter) | B16 on v15_nz **−0.000021** → **FAIL**: discrete nonlinear pairwise class-conditional dependence is in the pool (with S18-6 and GA²M, the structured-generative axis is closed) |
| 10:58 (11-30) | harvest 76: huyenah CatBoost/TE stack (`ext/ko76_conv`, LR over glm_te / glmboost_te / lgb+xgb digit-TE, OOF .95059, community folds verified, maxcorr .995); sofiagilka imbalance methods (3-fold own seed), mobeenfatimah tail-weighted rank blend, casati8 / areebbb / kalidenaiarys / kirikiti / ate111 re-runs = no OOF | on v15_nz **−0.000006** | null |

**S20-4 (11-30 11:05, before the number): GAM stacker.** The free LR treats each rank-logit member linearly; nonlinear member
terms were only tried on the 9-member stack_v5 (11-03, flat). Here: the 20 members with the largest |coef| in a full-pool
C .01 fit get a cubic B-spline basis (5 quantile knots) added next to their linear column; the rest stay linear. Same
nested split / non-zone fit / floor. `src/gam_stack.py`, arms C .01 / .003. **Bar:** ≥ +0.0001 over v15_nz 0.952852,
bootstrap P > .95. Expectation: ±0.00003 (rank-logit columns of a well-calibrated pool are near-linear in the log-odds).
Prior 3%.
| 11:30 (11-30) | **S20-4 GAM stacker** (`src/gam_stack.py`; linear control in the same run reproduces v15_nz **.952852** exactly) | spline top-20 C .01 **.952722** / C .003 .952753 | **FAIL** −0.00013 / −0.00010: per-member nonlinearity overfits; the rank-logit columns are already on the right scale (with 11-03, the nonlinear-stacker axis is closed) |

**S20-5 (11-30 11:45, before the number): derived-column residual features (lesson 15, never built here).** In the
original, velocity_score ≈ f(txn_count_last_24h, hours_since_last_txn) + noise (HGB R² .61) and merchant_risk_score ≈
g(merchant_category) + noise (R² .42); both the fitted part (AUC .646 / .619) and the residual (.631 / .669) carry fraud
signal in orig. f and g are fit on the 20k original rows only (leak-free), then pv = f(...), rv = velocity − pv, mc = g,
rm = mrs − mc are added to raw features of a shallow XGB (d3, lr .05, 2000 rounds, community split; `src/resid_leg.py`).
Arms: `resid_xgb` (raw + 4) and control `raw_xgb` (raw only, same params). **Bar:** resid_xgb on v15_nz ≥ +0.0001.
Expectation: solo +0.0002 over control at most, pool ≤ +0.00002 (the LM and the digit-TE trees model the joint). Prior 3%.
| 12:00 (11-30) | **S20-5 derived-column residuals** (`src/resid_leg.py`, f/g fit on orig; XGB d3 2000 rounds, 32 s/fold) | resid_xgb OOF **.94702** vs raw_xgb control **.94739** (resid lower on 4/5 folds) | on v15_nz **−0.000026** → **FAIL**: the orig-defined decomposition only adds noise for trees on 700k rows (f fit on 20k orig is a worse coordinate than the trees' own splits); lesson-15 residual axis closed for s6e11 |
| 11:58 (11-30) | harvest 77: asteriospanoras "will the top survive private" (re-uses pooled gpt2 s2026 / lm7 / megayak LM) + public board files dataset (test-only submissions), mobeenfatimah high-AUC ensemble (no output files), adilshamim8 / augustindinh / kalidenaiarys re-runs | — | null |

**S20-6 (11-30 12:05, before the number): isotonic-logit member transform.** The stacker's inputs are rank-logit (a
label-free marginal transform); raw logits (11-04) and within-fold ranks (11-05) both lost. Third transform: each
member → logit of its isotonic calibration P(y | member), fitted inside each nested training split (non-zone rows),
clipped at [1e-5, 1−1e-5], plus the rank-logit column kept as well (arm `iso+rl`) or replaced (arm `iso`). Same nested
split / C .01 / floor. `src/iso_stack.py`. **Bar:** ≥ +0.0001 over v15_nz, bootstrap P > .95. Expectation: iso ≈ −0.0001
(step functions), iso+rl ≈ 0. Prior 2%.
| 12:35 (11-30) | **S20-6 isotonic-logit transform** (`src/iso_stack.py`) | iso **.952666** / iso+rl .952488 | **FAIL** −0.00019 / −0.00036: in-split isotonic steps overfit the tails (few positives per step), doubling the columns overfits more. With raw logits and within-fold ranks, the member-transform axis is closed: global rank-logit stays |
| 12:50 (11-30) | **finals #2 re-check: hedge value vs A = v15_nz** (`src/hedge_value_v15.py`, 100 bootstraps, private sd scaled to 240k) | v14d_nz **+0.000006**; v15 ⊕ fortress w .2/.35/.5 **+0.000028/+0.000032/+0.000027** (OOF +0.000023/+0.000015/−0.000015); v15 ⊕ sameer wide w .2/.35 +0.000010/+0.000011 | fortress's **test file is off-surface**: its rank-logit corr drops OOF→test vs every file (v15 .9840→.9757, sameer .9965→.9880) while sameer/v14d hold or rise (.984→.986, .9994→.9996) → its hedge value is not trustworthy. The consistent alternative (sameer) is +0.00001 vs +0.000006: not worth a switch. **Finals unchanged: v15_nz + v14d_nz** |
| 12:58 (11-30) | harvest 78: kalidenaiarys "independent fold check" (98-model orth+LM stack OOF **.952332**, built from pooled public banks; GP-DVAE / pairwise increments on a 140k holdout only), sarveshchhetri ensembling study (own seed 7 folds, PR-AUC), sofiagilka / casati8 re-runs | — | null (no full community-fold member; their best stack is .0005 below v15_nz) |
| 14:05 (11-30) | harvest 79: **ahmednourallah "verified zero-fraud regions"** (zones z_a/z_b = Z1-Z4 variants with public edges + union of 1-D/2-D one-sided quantile cells with ≥750 support and 0 frauds in all 700k; claims +0.0002 public on 3 bases, 15,203 test rows parked); flamboo LR baseline, areebbb / ate111 / casati8 / sofiagilka re-runs | nested on v15_nz OOF (`src/ahmed_cells_nested.py`, cells re-mined per outer fold): MIN 750 **−0.002374** (43.6k val rows outside our zone, **48 positives**), MIN 1500 −0.001638 (34 positives); their zones alone +0.000037 but edges fit on all train (11-20 nested Z2/Z4: −0.00008…−0.00019 on 2 of 3 seeds) | null: "pure on train" one-sided cells are low-fraud (0.11%), not zero-fraud; their public gain is selection. Their exact full-data mask parks 16,062 test rows outside our zone (37k train rows, fraud-free by selection), i.e. a large move priced at ≈ −0.002. Z1∪Z3 floor stays |
| 14:58 (11-30) | harvest 80: peskovatskov LR "ru_timecycle_v4" (community folds verified, OOF .94185, `ext/ko80_conv`), mikhailnaumov XGB2_12 (md5 = pooled copy), areebbb "by a hair" pairwise-rank ladder | on v15_nz **−0.000007** | null |
| 15:58 (11-30) | harvest 81: flamboo LR baseline (community folds, OOF .94230, `ext/ko81_conv`), noahwinkelman two boosted models (80/20 holdout, no OOF), ahmednourallah zero-fraud cells LB re-run (priced at 14:05, −0.002 nested) | on v15_nz **−0.000039** | null |
| 16:58 (11-30) | harvest 82: narsil first try (submission only), georgymamarin "when higher AUC finds less" (analysis figures / queue-budget tables, no OOF), kalidenaiarys fold-check re-run | — | null |
| 17:58 (11-30) | harvest 83: rxj0102 "SOTA stack honest baseline checks" (submission only), sameershaikh ranking lab (log only), mathsonchain write-up re-run (submission only) | — | null |
| 18:58 (11-30) | harvest 84: francescoalbanese GBDT v1.2 archive (CatBoost/LGBM/XGB, seed 42, split may be 3-fold → not certainly community folds; `ext/ko84_conv`, OOF .9450/.9445/.9406, maxcorr ≥ .947); goutamsharma vault re-run (corr 1.0/.998 with harvest 60 = duplicate); narsil / georgymamarin re-runs | francescoalbanese 3 on v15_nz **−0.000017** | null |
| 19:58 (11-30) | harvest 85: only francescoalbanese GBDT v1.2 re-run (18:09; priced in harvest 84) | — | null |
| 20:58 (11-30) | harvest 86: cartoonistbeard EDA + XGB blend (`ext/ko86_conv`, OOF .95179, maxcorr only .951 → folds unverified), evgendvorkin "wide LM stack OOF .952766" (no output files) | cartoon on v15_nz **−0.000027** | null |
| 22:17 (11-30) | harvest 87 (final): francescoalbanese GBDT re-run only (priced in harvest 84) | — | null |

### 11-30 hand-off (22:20) — final session
- **No new best; nothing submitted today.** Finals stay **pool_v15_nz (#1, OOF 0.952852) + pool_v14d_nz (#2, 0.952792)**,
  both on the board. ⚠️ The user selects both **manually** before **11-30 23:59 UTC (00:59 CET)**: auto-select = best public
  = unreliable.
- Day 20: six own pre-registered arms all FAIL (S20-1 robust stacker, S20-2 spectral truncation, S20-3 TAN, S20-4 GAM stacker,
  S20-5 orig derived-column residuals, S20-6 isotonic member transform). Harvests 75-87 (≈ 40 kernels) null. The public
  "verified zero-fraud cells" (+0.0002 public claim) priced nested at −0.002. Finals #2 re-checked by hedge value; the one
  higher-hedge candidate (fortress blend) has an off-surface test file → unchanged.
- Package: `kaggle.compare.finals_hedge_value` + `oof_test_corr_drift` (tests, gate green); the select-finals skill uses them.
- Post-mortem (after private LB): compare v15_nz / v14d_nz private vs public; check whether the zone floor and mlp4 held up.
