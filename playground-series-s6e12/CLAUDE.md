# Predicting Employee Attrition (playground-series-s6e12)

**Task**: binary classification — predict `attrition` (`Yes`/`No` in the CSV; `build_features()` maps Yes→1). Submit a probability.
**Metric**: AUC-ROC
**Deadline**: 2026-12-31 23:59 UTC — **queried from the source**, `kaggle competitions list -s playground-series-s6e12`
and the Timeline page (start 2026-12-01), on 2026-12-07. Never carry a deadline that no document sourced: an unsourced "~Aug 2" ran
through 22 days of s6e7 planning and the real date was Jul 31, which deleted the endgame
margin the whole protocol assumed.

---

## ⚠️ CRITICAL: Row-order invariant — always load labels and IDs through build_features()

`features.py::build_features()` sorts every dataframe by `["id"]`. Predictions
are saved as keyed parquet (`results/oof_<model>.parquet` with `id`, `fold`, `pred`) through
`data_science_stuff.kaggle.predictions`, and `load_predictions(results, name, ids)` aligns them by
id. Any script that loads `y` or ids **must** still go through `build_features()`, or labels and
predictions silently misalign (→ ~0.5 AUC / garbage submission):

```python
# CORRECT
y = build_features(pl.read_csv(DATA_DIR / "train.csv"))[TARGET].to_numpy()
test_ids = build_features(pl.read_csv(DATA_DIR / "test.csv"))["id"].to_numpy()

# WRONG — raw CSV order ≠ build_features() order
y = pl.read_csv(DATA_DIR / "train.csv")[TARGET].to_numpy()
```

---

## ⚠️ No data leakage — fold-aware rules

Violating these produces inflated OOF scores that do not transfer to the leaderboard.

1. **Target encoding is fold-aware, NEVER global.** Fit any `TargetEncoder` / smoothed
   target-rate feature on the fold's training split only, then `transform` the val split:
   ```python
   # CORRECT                                  # WRONG — leaks val targets
   te.fit_transform(X_tr[["c"]], y_tr)  # te.fit(X[["c"]], y)
   te.transform(X_val[["c"]])
   ```
2. **Group stats over feature columns** (no per-row targets) may use the full raw train CSV as
   global priors — if used, document that choice here explicitly.
3. **Test features must be computable without the target.** Sequential/lag features on test
   shift by ≥1 row.

---

## Dataset

| Split | Rows | Columns |
|---|---|---|
| train | 699,689 | 29 (id + 27 features + target) |
| test  | 299,867 | 28 |
| original (`data/orig/employee_attrition_hr_2026.csv`) | 5,000 | 29 (`employee_id` instead of `id`) |

Original: [uditjain13/employee-attrition-and-hr-analytics-2026](https://www.kaggle.com/datasets/uditjain13/employee-attrition-and-hr-analytics-2026),
loaded by `features.load_original()` with ids -1..-5000.

Target: 17.79% `Yes` in train, 17.90% in the original. No missing values in any split.

### Raw features

- **Numeric (20)**: age, job_level (1-5), monthly_income, stock_option_level (0-3), salary_hike_pct,
  years_at_company, total_working_years, years_since_promotion, num_prior_companies (0-8),
  commute_minutes, overtime_hours_per_week, business_travel_days_per_year, training_hours,
  manager_support_score, burnout_score, engagement_score, work_life_balance_score,
  performance_rating (2-5), last_review_score, perceived_ai_job_risk. The floats have 1 decimal;
  the 1-10 scores take ~91 values each. Only monthly_income has high cardinality (5.4k values).
- **Categorical (6)**: gender (4), marital_status (3), education_level (4), department (8),
  job_role (25), work_mode (3).
- **Boolean (1)**: uses_ai_tools_at_work.

---

## Key EDA findings (day 1, 2026-12-07)

- Single-feature AUC (train / original): engagement 0.779 / 0.720, burnout 0.778 / 0.725,
  manager_support 0.714 / 0.673, work_life_balance 0.681 / 0.641, overtime 0.664 / 0.638,
  performance_rating 0.625 / 0.595, salary_hike 0.623 / 0.605. Demographics (gender, marital,
  education, department, AI tools) are ~0.50-0.51 in train.
- **The synthetic train is more separable than the original on every top feature.** The original
  is only learnable to ~0.773 CV AUC (LR on one-hot, 5-fold) and 0.743 (HGB). So the original
  label is noisy, and the generator sharpened the score→label relation. Public notebook title:
  "The Generator Sharpened Every Driver". Original LR beating HGB suggests an additive
  (logistic-score) label rule. Reverse-engineering that rule is the day-2 task (root lesson 15).
- LB top on 2026-12-07: 0.83945. Public notebooks already share OOF banks ("265 OOF bank",
  "16-model stack, OOF shared") and a generative-transformer leg ("GenTF").

---

## Current best

**pool_v3 OOF 0.837772** (2026-12-07, submitted) — nested LR over 401 public members + own BPE LM; LGBM baseline 0.83553

| Model | OOF AUC | Script |
|---|---|---|
| LGBM (raw features, untuned) | 0.83553 | `src/baseline.py` |

---

## Feature engineering

All features implemented in `src/features.py::build_features()` (+ `compute_group_features` if used).

### What didn't help

| Idea | Δ AUC | Why |
|---|---|---|

---

## Modelling notes

- **Shared utilities live in `data_science_stuff.kaggle`** (io / device / cv / blending /
  decision / encoding / stacking / screening / shift / models) — import, never copy,
  season-specific scripts.
- **CV**: `run_cv` from `data_science_stuff.kaggle.cv` (5-fold stratified, random_state=42 on id-sorted rows = the community folds).
  Every run is registered by `save_cv_result` in `results/runs.jsonl` (committed) — browse with
  `python -m data_science_stuff.kaggle runs list results/` or `make mlflow-ui`.
- **GPU**: 6 GB local card; LightGBM device is probed by `kaggle.device.get_lgbm_device`.
- **GPU memory rule (all PyTorch scripts)**: `del` model + optimizer + tensors before returning
  from each fold; call `torch.cuda.empty_cache()` after each fold/trial in the outer loop.
- **Categoricals**: pandas `category` with a shared train+test level set for LGBM/XGB.

- **AUC is rank-based**: no threshold/decision layer. Predictions are the positive-class probability.

---

<!--
Keep this section once the easy gains are gone and every candidate reads ±0.0003. Delete it
while the score is still moving in units of 0.001. The rules behind it are in the repo root
CLAUDE.md ("Campaign lessons"); this is where you record *this* competition's numbers.
-->

## Plateau protocol

- **Pre-registration.** Before running a candidate, write here: the arm, the instrument, the
  prior (what you honestly expect), and the pass/fail bar. **Bars do not move after the number
  lands.** A clean negative against an unmoved bar is a successful experiment.
  Commit it before launching:
  `python -m data_science_stuff.kaggle prereg PR-<n> <competition>/CLAUDE.md -m "<bar>"`, and
  pass `prereg="PR-<n>"` when registering the run — the registry then records whether the
  `prereg:` commit predates the run (`prereg_before_run`).
- **Screening bar.** Screen by the decay exponent
  (`data_science_stuff.kaggle.screening.screen_mechanism`), then by magnitude at the deployed
  ensemble size — never by a single-member read, and never by "significant at every seed".
  Instrument calibration measured on this competition:
  | control | expected `b` | measured |
  |---|---|---|
  | mean shift (`mean_shift_control`, label-consuming, quarantined) | ≈ 0 | <b> |
  | selection noise (`selection_null_arms`) | ≈ -0.5 | <band> |
  | variance reduction (`variance_reduction_control`) | ≈ -1 | <b> |
- **Deliverable bar**: <the delta, at the deployed configuration, that would actually change a
  submission>. Discard candidates whose plausible effect is below it — they are unrankable by
  any signal available, so they are never worth a submission slot.
- **Combiner route.** If the deliverable is a stack, state whether the lever has a route to it:
  a stack over multi-seed breadths absorbs both added legs and improved legs. Only a leg that
  differs *in kind* moves it.
- **Cache keys** must encode every dimension that varies (tag, seed, fold, *and* the variant) —
  a colliding key silently serves a stale block.
- **Vetoes log**: <numbered list of closed lever classes, each with the measurement that closed
  it — so a later session does not re-pitch one>.

---

## Final submission selection

At competition end, select finals with the `select-finals` skill: rank by **OOF CV, not public
LB**. On a dense leaderboard the shiniest public score is often the one that memorized the
public split (fingerprint: suspiciously small CV→LB gap on a submission whose
calibration/threshold weights were fit post-hoc). Pick two *diverse* finals; if forced to one,
prefer the ensemble/stack.

---


## Day 1 session (2026-12-07, 10:00 → 22:00)

Measured facts:
- **Mostly additive label**: LR on one-hot + standardized numerics OOF **0.83105** vs LGBM 0.83553. LR fit on the
  5k original rows scores 0.8159 on train; train-fit LR scores 0.7791 on the original. Train coefficients are the
  original's, sharpened (burnout 0.60 vs 0.36, engagement −0.53 vs −0.24; norm ratio 1.28).
- **Not positive-limited** (XGB d4, fold 1): all rows 0.83601; 50% of positives 0.83545 (−0.0006); 25% 0.83447;
  50% of negatives 0.83582 (−0.0002). s6e11 lost 0.0017 per halving. → the gap to the public stack is model bias,
  not data: capacity/length levers (bigger, longer LMs) can pay here, unlike s6e11.
- No duplicate feature vectors in train, no test↔train or train↔orig exact matches; no one-class value zones
  (lesson 9b screen: every numeric's positive and negative ranges coincide).
- GReaT fingerprint: train label rate 17.79% = original 17.90% although every feature is sharpened → the label was
  **not** sampled tempered → consistent with GReaT's default conditional sampling (label column first, drawn from
  the original's empirical rate), then features at T≈0.7 given the label → the label-first Storyteller is the
  Bayes-shaped model.
- Public state (12-07): best singles 0.8369-0.8370 (hier-PVTE LGBM, generative transformer "gtf_big", megayak GLM-boost);
  honest nested stacks 0.8377-0.8379 over 240-265 public members; LB top 0.83945; public stacks read ~+0.0012 on LB vs CV.

| Time | Run | Description | OOF AUC / result |
|---|---|---|---|
| 12-07 10:00 | harvest 1: 27 public sources (goodpjw Part-4 dataset list) → `data/public_oof/` (2.6 GB, gitignored), multi-column parquet banks → `data/public_conv/` (id-aligned) | — | 350 members load with the expected AUCs (row order = ours) |
| 12-07 10:38 | **pool_v1** = nested L2-LR C .01 on rank-logits over 304 public members (`src/pool_stack.py --ext data/public_oof data/public_conv --dedup 0.9999 --C 0.01 --drop blend stack ensemble submission pooled fusion _avg mean_`; cached `results/pool_v1.npz`) | **0.837673** | = public honest stacks (0.8377-0.8379). **Submitted.** Best single members 0.83705 (hpvte LGBM), 0.83694 (gtf_big) |
| 12-07 | pool_v1 residual scan (cross-fitted isotonic calibration; 228 1-D and 24k 2-D cells) | max \|z\| 2.48 / 4.08 | null level → no coarse blind spot. (With 1-parameter Platt the scan shows \|z\| 8.7/15 along engagement/burnout: that is the curved score→probability map, not missed structure; always calibrate isotonically before a residual scan) |
| 12-07 | test-side audit: corr(member, pool mean) test − OOF, all 304 members | min −0.0003, median +0.0013 | no member's test file is from another version than its OOF → test side sound |
| 12-07 | naive Bayes (per-value LLR, all 27 fields), fold 1 | 0.82522 | < LR 0.8311: fields are dependent given y; density shortcuts are out |
| 12-07 10:55 | pool_v1 C sweep (cached matrix, `src/pool_lab.py`) | C .03 0.837637 / .01 0.837673 / **.003 0.837716** | stronger L2 for the bigger pool (s6e11 lesson); try .001 next |
| 12-07 | public generative-LM facts (read, not run): masayakawamata GPT-2 small target-first text LM 5-fold **0.83477**; field-token generative transformers 0.8362-0.8369 (gtf_big best); any-order field-token TF: 16-order average +0.003 over CSV order, adds +0.00002 to a 190-member stack (rho .99 with the other generative members) | — | on this data exact-value tokens beat GPT-2 BPE text by ~0.002 solo → motivates PR-2 |
| 12-07 11:00 | harvest 1b: 11 more OOF datasets (dariushafshar 191-model super-bank incl. 10-fold members, qiuqiuh GenTF + pure-Bayes LLR bank, zhurunda, sametsssx, noir1112, sirrajnish, sanikamal logits, dhananjayk own members, aphoristicartist, k34 NLL surprise, masa GPT-2) → `data/public_oof2/`, converted → `data/public_conv2/` | — | pool_v2 = everything, C .003/.001 (running) |
| 12-07 11:30 | **pool_v2** = harvest 1 + 1b (700 loaded, 401 after dedup .9999; `--ext data/public_oof data/public_conv data/public_oof2 data/public_conv2`, cached `results/pool_v2.npz`) | C .003 0.837733 / **C .001 0.837744** / C .0003 0.837711 | +0.00007 over submitted pool_v1 (< +0.0001 bar → not submitted); banks saturating (+100 members = +0.00003 at equal C). Top weights: generative/causal AR members (shahriar gen_ar_v2, dimitrios causal_rev/causal/csv_order) |
| 12-07 11:37 | pool_v2 family ablation (nest seed 7, C .001): 62 members matching gen/gtf/causal/gpt/nll/AR (a few by bank name only) | without them **−0.00026**; them alone **0.83769** (all 401: 0.83774) | **the generative family carries the pool** (unlike s6e11, where LMs were absorbed by a broad pool) → a stronger or different generative LM is the lever with headroom here |
| 12-07 11:51 | **PR-1 BPE label-first LM** folds 3, 4 (Kaggle `s6e12-clm-b`; 342 rows/s on T4, ~1.9 h/fold incl. K=4 val + K=2 test scoring) | f3 **0.83593** / f4 **0.83685** (masa GPT-2 text: .8341/.8353; megayak GLM-boost .8360/.8376) | `fold_member_eval` inside pool_v2: f3 **+0.000090**, f4 +0.000006 (maxcorr .990/.991) → ~+0.00005 so far; folds 1, 5, 2 running |
| 12-07 13:56 | **PR-1 BPE LM leg** assembled (`src/lm_assemble.py _clm_first_ep8_first lm_bpe_ep8`) | folds .83631/.83697/.83593/.83685/.83618, OOF **0.83643** | pool_v2 + leg (nested, C .001): **+0.000028 → FAIL** (bar +0.0001). Fold-level reads (f3 +0.00009, f4 +0.00001) overstated it; absorbed by the 62 public generative members like s6e11's LMs. Kept as a member (pool_v3) |
| 12-07 15:00 | **pool_v3** = pool_v2 sources + lm_bpe_ep8 (402 members, C .001; cached `results/pool_v3.npz`) | **0.837772** | +0.0001 over pool_v1 → **submitted** (current best) |
| 12-07 15:40 | **S-1 stacker screen**: pool_v3 rank-logits + the 37 generative members' raw standardized log-odds as extra columns (nested, C .001) | **+0.000045** | positive but < +0.0001; rank_logit discards the LLR scale, which carries a little signal for the family that carries the pool. S-2 (rank + raw for all 402 members, C .001/.0005) running |
| 12-07 15:20 | **S-2**: rank-logit + raw standardized log-odds for all 402 members (804 cols, nested) | C .001 **+0.000064** / C .0005 +0.000038 | below +0.0001 alone; carry into pool_v4 together with new own legs |
| 12-07 15:25 | **instrument calibration**: paired row bootstrap (100×) of pool_v3 − pool_v2 OOF AUC | delta +0.000028, **sd 0.0000078**, P(≤0) 0 | one-leg pool deltas ≥ ~+0.00002 are statistically real here; the +0.0001 bar is about private-LB relevance, not significance → accumulate real small gains into one rebuild |
| 12-07 16:45 | **PR-2 pilot-b** (fold 1): value tokens distilgpt2 ep16 / BPE distilgpt2 ep16 | **0.83018** / 0.83595 (BPE ep8 0.83631) | fold_member in pool_v3: −0.000006 / +0.000012 → **value tokens FAIL** (−0.006 solo: 7.9k per-value embeddings overfit; also only 12% faster, 387 vs 345 rows/s, the 7.9k-way masked softmax eats the shorter rows). BPE length saturated at ep8. Value-token arms A/B (pilot-a, stuck QUEUED 5 h) cancelled before running |
| 12-07 18:00 | **pool_v4** = pool_v3 members as rank-logit + raw log-odds (`pool_stack.py --rank_raw`, raw test standardized with the OOF mean/sd; 394 raw columns) | **0.837839** | +0.000067 over pool_v3 (paired bootstrap sd 0.000017, 3.9 sd, P(≤0)=0; test corr .9953) → **submitted** (real gain; on the board so it is selectable as a final). The **test-scale guard** dropped 8 raw columns: all `predicting-employee-attrition-harme` members have test files ~+1.3 sd off their OOF scale (refit/recalibrated test) — harmless as rank-logits, wrong as raw columns |
| 12-07 20:18 | **pilot-a** (Kaggle T4, fold 1): BPE gpt2-124M ep8 (154 rows/s); BPE label-anywhere ep8 (reads first / last / any) | 0.83610; 0.83512 / 0.83450 / 0.83499 (distilgpt2 ep8 0.83631) | fold_member in pool_v3: +0.000002; −0.000009 / −0.000008 / +0.000004; with ep16 all five jointly **+0.000013** → **all FAIL**. Capacity (as s6e10/s6e11), label position and length are absorbed; only *fixed orders* (PR-3) remain on the LM axis |

**PR-2 (12-07 11:20, before any number): field-token LM on a pretrained GPT-2 body** (`clm_leg.py --value_tokens`: each
(column, value) is one token whose embedding starts as the mean of GPT-2's embeddings of the value's BPE pieces; a
per-position additive mask makes the output an exact per-field softmax, as in the public field-token transformers;
rows 57 tokens instead of ~95). Fold-1 pilots on Kaggle (`s6e12-pilot-a`/`-b`, label first, 20% negatives, K=4):
A value tokens distilgpt2 ep8 (paired with PR-1's BPE fold 1 = same recipe), B value tokens gpt2-124M ep8, C value
tokens distilgpt2 ep16, D BPE distilgpt2 ep16. Instrument: fold-1 solo AUC and `src/fold_member_eval.py` (new column
inside the cached pool matrix on fold-1 rows). **Bar:** fold_member delta ≥ +0.0001 for the best arm → full 5-fold leg
(Kaggle, overnight). Rationale: public field-token TFs are trained from scratch; pretraining gives rare values a
meaningful start and the model a prior over number structure (whole-number steps). Honest expectation: solo 0.8365-0.837
(≈ gtf_big), delta +0.00003 (rho ≥ .99 with the public generative members) → likely FAIL on the pool bar. Prior 20%.

**PR-1 (12-07 10:05, before the number): label-first compact GPT-2 LM leg** (`src/clm_leg.py` from s6e11, distilgpt2,
label first, 8 epochs, lr 2e-4, bs 64, 20% of negatives, K=4 val / K=2 test; Kaggle `s6e12-clm-a` folds 1,5,2 and
`s6e12-clm-b` folds 3,4). Instrument: solo OOF AUC, then the nested pool delta (pool over the public banks ± this leg).
**Bar:** pool delta ≥ +0.0001. Honest expectation: solo ~0.836-0.837 (public generative transformers 0.8362-0.8369);
pool delta +0.00005-0.0002 (our tokenisation = GPT-2 BPE pieces with pretrained weights, a different view from the
public field-token transformers). Prior 35%.

**PR-3 (12-07 13:45, before any number): fixed-order value-token LMs** (`clm_leg.py --value_tokens --order orig_desc |
orig_asc`, K=1; Kaggle `s6e12-pilot-c`, fold 1, distilgpt2 ep8, 20% negatives). Orders = fields ranked by single-feature AUC
on the *original* 5k rows (no train labels), strongest first / strongest last. Rationale (measured 12-07 12:00 on pool_v2):
public fixed-order causal members (CSV, reversed CSV) correlate .975-.979 with each other and ~.985 with the strongest
generative members, vs .990-.996 among order-averaged ones, and earn large stack weights despite solo 0.8353-0.8358 →
a fixed order is a distinct error "view". **Bar:** fold_member delta ≥ +0.0001 for either order, or ≥ +0.00015 for both
jointly → full 5-fold legs (one per order). Expectation: solo ~0.8355-0.836, maxcorr ~.985, delta +0.00003-0.0001 each.
Prior 25%.
**PR-3 amended (16:55, before any PR-3 number):** the value-token base failed (PR-2), so the fixed orders run on the
BPE base instead (`--order orig_desc|orig_asc`, distilgpt2 ep8, K=1; Kaggle `s6e12-pilot-c` v2); same bar. Also on Kaggle
(`s6e12-pilot-a` v2, no bar change): BPE gpt2-124M ep8 (capacity) and BPE label-anywhere ep8, read the same way.

### 12-07 hand-off (21:30)
- **Best submitted: pool_v4 0.837839** (rank-logit + raw log-odds stacker over 401 public members + own BPE LM; submitted
  18:45). pool_v3 0.837772 and pool_v1 0.837673 are also on the board. Finals (12-31) by nested CV.
- **In flight on Kaggle (P100, watcher `logs/kq3.sh` → `logs/kq3.out`, auto-downloads to `kaggle_out/<slug>/`):**
  `s6e12-pilot-c` = PR-3 fold 1 of both fixed-order BPE legs (orig_desc / orig_asc, with test), `s6e12-desc-full` = folds 2-5
  of orig_desc (pushed 20:18), `s6e12-asc-full` = folds 2-5 of orig_asc (queued in the watcher; pushes when a session frees).
  If the PC rebooted overnight the watcher is dead: re-push `asc-full` by hand (`kaggle kernels push -p kaggle_kernels/s6e12-asc-full
  --accelerator NvidiaTeslaP100`) and download finished kernels with `kaggle kernels output alessandrosanvito/<slug> -p kaggle_out/<slug>`.
- **RESUME:** (1) read PR-3 on fold 1: copy `kaggle_out/s6e12-pilot-c/_clm_p_{desc,asc}_first/` to `results/`, run
  `src/fold_member_eval.py _clm_p_desc_first _clm_p_asc_first --pool pool_v3 --fold 1 --joint` (bar in PR-3); (2) when the
  full runs land, merge their folds into the same dirs, `src/lm_assemble.py _clm_p_desc_first lm_bpe_desc` (and asc), price
  with `src/pool_lab.py --pool pool_v3 --add results/lm_bpe_desc_oof.npy ...`, rebuild with `pool_stack.py --rank_raw --ours
  lm_bpe_ep8 lm_bpe_desc lm_bpe_asc` and submit if ≥ +0.0001 over pool_v4 (or real by bootstrap and ≥ +0.00005 → board candidate).
- Closed today: value tokens (PR-2), LM length ep16, gpt2-124M, label-anywhere reads, naive Bayes; residual scan clean; no
  test-file version mismatch in the bank (but one source's test scale is off → guard in `--rank_raw`).
- Kaggle GPU this week: ~2 × 2 h (round 1) + ~3 h (pilot-b) + ~3.5 h (pilot-a) + overnight P100 runs ≈ 20 h of ~30.
- Next own ideas (not yet run): several more fixed orders if PR-3 passes (CSV/reverse already public; e.g. dependency-chain
  orders, `--order` takes any comma list); re-harvest public banks once per session (new OOF datasets appear daily).

## Day 2 session (2026-12-08, 09:00 → 22:00)

LB 09:00: top 0.83945 (URAD, 12-01), ours 0.83897 (#~17; a dozen teams at 0.83897-0.83903 = the public blends).

| Time | Run | Description | OOF AUC / result |
|---|---|---|---|
| 12-08 09:05 | **PR-3 fixed-order BPE LM legs**, full 5 folds (Kaggle P100 overnight; `lm_bpe_desc`, `lm_bpe_asc`) | desc folds .83565/.83591/.83403/.83618/.83476, OOF **0.83530**; asc OOF **0.83423** | pool_v3 + leg (pool_lab, C .001): **−0.000005 / −0.000004 → FAIL**. A fixed order on the BPE base is absorbed; the LM-variant axis (value tokens, capacity, length, label position, fixed order) is closed |
| 12-08 09:10 | screen: generator memorisation via `monthly_income` (98.2% of train incomes occur in the original, 3,864 distinct there) | income-source row shares 5.29 fields vs 4.01 for a random original row; its label AUC **0.503** | **null**: the generator does not copy rows; the original's per-row label noise is not inherited |
| 12-08 09:12 | screen: id-order structure (label autocorrelation, pool_v4 residual lags 1/2/10, 1000-id block means, feature lag-1 corr) | all ≈ 0 (block sd .0101 vs .0104 expected) | **null**: ids are a random permutation |
| 12-08 09:25 | screen: nearest-original distance d1 (20 numerics, orig-standardized) as a confidence modulator of pool_v4 | pool AUC by d1 quintile .807 → .862; nested LR [z, d1, z·d1] **0.837836** vs z alone 0.837837 | **null**: far rows are extreme rows, the pool already ranks them |
| 12-08 09:20 | harvest 3 (once per session): k32 fixed-order GenTF (3 orders × plain/wllr), k40 exact-value GenTF (4 orders × 2) + k42 10-fold CatBoost/LGBM, noir1112 v3, next2060 (GLM-boost pair, TabM, RealMLP ×5 seeds), ramprasad v4 → `data/public_oof3`, `data/public_conv3` | — | georgymamarin "55 models" = the members we had. pool_v5 running |

**PR-4 (12-08 09:20, before any number): class-conditional latent-class mixture leg** (`src/mix_leg.py`). P(x|y) =
Σ_k π_k Π_j θ_kj(x_j), K components per class, fit by EM on the fold's training rows of each class (fields as exact-value
codes; `monthly_income` as 256 label-free quantile bins over train+test; Dirichlet smoothing). Score = log P(x|1) −
log P(x|0) + prior log-odds, averaged over 3 EM restarts. K chosen per class by held-out log-likelihood on an inner 10%
split (label-free criterion, never the scored fold). Rationale: the generative family carries the pool (−0.00026 without
it) and every generative member is an autoregressive transformer; a mixture-of-products density has a different
inductive bias (global latent clusters instead of chained conditionals), so its estimation errors should differ in kind.
Naive Bayes (K=1) = 0.82522 on fold 1. Instrument: fold-1 solo AUC, then `fold_member_eval` inside the latest cached pool.
**Bar:** fold_member delta ≥ +0.00005 on fold 1 → full 5-fold leg (then the pool bar +0.0001 / real-by-bootstrap
≥ +0.00005 applies). Expectation: solo 0.830-0.834 (below the AR members), maxcorr ~.97, delta 0 to +0.00005. Prior 15%.

| 12-08 09:55 | **PR-4 mixture leg, fold 1** (Kaggle P100 `s6e12-mix-p1`, 14 min; K ∈ {128, 512, 2048} by inner held-out ll → 128/128, 3 restarts) | solo **0.78646** (< naive Bayes .82522) | fold_member in pool_v3: **−0.000024**, maxcorr .854 → **FAIL**. Held-out ll is best at the smallest K for both classes: a separate density per class spends its capacity on the joint of x, and the density errors do not cancel in the log-ratio (the AR members share one network across both labels, so they do). Generative families that fit P(x\|y) per class separately are closed |

| 12-08 10:30 | **pool_v5** = pool_v4 recipe + harvest 3 (`--rank_raw`, C .001; cached `results/pool_v5.npz`, 3.4 GB; `pool_stack.py --from_cache` added: the bank load alone takes ~20 min) | **0.837835** | vs pool_v4 0.837839 → **harvest 3 null** (new fixed-order / exact-value GenTFs and 10-fold trees absorbed) |
| 12-08 10:35 | **per-fold member normalisation** (cached pool_v3; rank-logit within each community fold instead of over all OOF rows) | pooled 0.837774 → **0.837807**; per-fold-mean AUC 0.837784 → **0.837808** | **+0.000024 on the fold-invariant metric** → real stacker fix. Members' pooled-minus-per-fold AUC: mean −0.00024, worst −0.0116 (some public members carry large fold-model scale shifts that a global rank turns into noise; test files have none). `pool_stack.py --perfold` (raw columns standardized per fold, test mapped with the mean of the per-fold mean/sd) |

| 12-08 11:22 | **pool_v5pf** = pool_v5 with `--perfold` (C .0005/.001/.002) | .837813 / .837837 / **0.837840** | vs pool_v5 .837835 → **+0.000002: null at the deliverable**. The per-fold gain seen on rank-only pool_v3 is already carried by the raw columns of `--rank_raw`. Submitted 14:30 on user prompt (unused daily slot; same OOF as pool_v4, newest member set → selectable as a final; its LB delta vs pool_v4 is public noise) |
| 12-08 11:25 | adversarial validation train vs test (LGBM, 5-fold, raw columns) | AUC **0.5002** | no covariate shift → OOF ranks sub-0.001 candidates reliably here (unlike s6e7) |
| 12-08 11:25 | read: utkarshkviim "Do one-tick public gains survive private?" (600 simulated 20/80 splits of OOF) | public SE per file **0.0019**, private 0.0008; a step moving ranks by 1e-5 carries ~1.1 ticks of public noise | the LB top (0.83945 vs our 0.83897) is within public noise/selection; private is decided by real OOF gains → keep pricing on OOF only |

| 12-08 11:30 | **PR-6 LM-boost** (`lmboost_leg.py`; base = mean of lm_bpe_ep8/desc/asc log-odds, OOF 0.83657) | v1 raw base: OOF **0.83629** (every fold below its base); v2 Platt-calibrated base (a≈.93, b≈−.14 per fold): **0.83652**, early stop at 5-97 trees | **FAIL** (solo below its own base; no pool pricing needed). Uncalibrated, the trees spend splits on the LM's scale (log-loss gain, rank loss); calibrated, they find nothing. → raw-field trees see **no structure the LMs miss**; the pool's +0.0012 over the best LM is error averaging across many independent estimates, not missed structure |

| 12-08 11:50 | screen: member-dispersion shrinkage (row sd of standardized member rank-logits, all 402 / 63 generative; nested LR [z, s, z·s] on pool_v4) | 0.837838 / 0.837837 vs 0.837837; z·s coef −0.004 | **null**: member disagreement carries no uncertainty signal the logit-space LR lacks (third confidence-modulator null after d1 and segments) |

| 12-08 14:20 | **PR-5 hybrid LM, arm B λ=10, fold 1** (Kaggle T4 `s6e12-hyb-t4`, 179 rows/s, 2.6 h) | solo **0.83480** (paired gen-only PR-1 f1 0.83631: **−0.0015**) | fold_member in pool_v3 **+0.000000**, maxcorr .9905 → **FAIL**. With 10× s6e11's positives the discriminative term still costs the LM solo accuracy → the s6e11 diagnosis (too few positives) was wrong; the cost is intrinsic. Hybrid objectives closed in all doses (s6e11 λ .1/1, s6e12 λ 10) |

| 12-08 14:55 | screen: tighter member dedup on cached pool_v5 (greedy by AUC on rank corr, raw twins dropped with their member; nested C .001/.002) | dedup .999 (386 members) **0.837800** / .998 (326) 0.837769 / .995 (166) 0.837752 vs .9999 (433) 0.837835 | **monotone loss**: members at rank corr .995-.9999 still carry independent signal that the L2 stacker averages; near-copies are not stacker noise → keep dedup .9999 |

| 12-08 18:30 | harvest 4 (evening): superduperspacezebra k50 BPE-NLL trees (3) + k52 original-Parzen-kNN trees (2, solo .83704), dimitrios v2 (+3: m022, m027, m028 causal_perm4) → `data/public_oof3/k50`, `data/public_conv3/dimi_v2`. **pool_v6** = pool_v5pf recipe (`--rank_raw --perfold`, C .002) + these (cached `results/pool_v6.npz`) | **0.837848** | +0.000008 over pool_v5pf, +0.000009 over pool_v4 (≈1 sd) → below bar; submitted 18:30 as the newest finals candidate |

| 12-08 20:30 | harvest check 5: datasets updated since 14:00 UTC | dhananjayk own-members (manifest/lb_history only; prediction files byte-identical) | nothing new → pool_v6 stays the best OOF |

**PR-6 (12-08 11:26, before any number): LM-boost leg** (`src/lmboost_leg.py`, CPU): LightGBM (raw fields, native
categoricals, 15 leaves, lr .03, inner-10% early stopping, never the scored fold) with `init_score` = our LM log-odds
(mean of lm_bpe_ep8 / desc / asc OOF logits on train rows, their test means on test), so the trees fit only what the
LMs miss. Rationale: the public trees that consume generative evidence (k34 hpvte-NLL LGBM/XGB) hold top-5 pool weights;
ours would start from a different generative base (BPE LMs, 3 orders). Caveat: the train rows' LM values are OOF from
models that saw the GBDT's val fold (the usual second-level subtlety, same as the pool stack). Instrument: pool_v5 cached
+ leg (`pool_lab.py --pool pool_v5 --add`, nested C .001). **Bar:** delta ≥ +0.00005. Expectation: solo 0.8370-0.8375,
delta +0.00002. Prior 15%.

**PR-5 (12-08 10:25, before any number): generative-discriminative hybrid LM** (`clm_leg.py --disc_w λ`): the PR-1 recipe
(distilgpt2, label first, ep8, lr 2e-4, bs 64, 20% negatives, K=4 val) trained from scratch with loss = token-mean gen
NLL + λ · CE of the model's own Bayes readout (each row assembled with its true and its flipped label under one column
order; readout = ll(true) vs ll(flip)). Arms (Kaggle 2×T4, fold 1, no test): A λ=1, B λ=10 (row-level BCE vs ~83 tokens
of gen NLL ≈ 1:83 and 1:8). Paired reference: PR-1 fold 1 0.83631. Why re-open an avenue s6e11 closed (PR-8/10/22:
−0.0005 to −0.0013 solo): every s6e11 failure was diagnosed as ~9k positives overfitting 82M params; s6e12 has ~100k
positives per fold and is not positive-limited, and PR-4 just showed that where the gen capacity goes (all of x vs the
label-relevant part) is what decides a generative leg. **Bar:** best arm fold_member delta ≥ +0.00005 (pool_v3, fold 1)
→ full 5-fold leg. Expectation: solo 0.8360-0.8370, delta 0 to +0.00005 (the readout is still the same kind as the gen
members). Prior 15%.
**PR-5 amended (10:45, before any number):** the 2×T4 kernel sat QUEUED 25 min; re-pushed as `s6e12-hyb-b` on a P100 with
arm B (λ=10) only (two arms on one GPU would cost ~7 of the week's ~10 remaining GPU hours). Same bar.

### 12-08 hand-off (15:10, updated at session end)
- **Best OOF on the board: pool_v6 0.837848** (18:30); pool_v4 0.837839 and pool_v5pf 0.837840 also submitted.
  LB 12-08 09:00: ours 0.83897, top 0.83945 = inside public noise (public SE 0.0019 per file).
- Closed today (all against pre-registered bars or as screens): PR-3 fixed-order LMs, PR-4 per-class mixture density,
  PR-5 generative-discriminative hybrid (λ 10, intrinsic −0.0015 solo), PR-6 LM-boost; memorisation, id order,
  nearest-original and member-dispersion modulators, per-fold normalisation (null with --rank_raw), tighter dedup
  (monotone loss), harvest 3 (null). No covariate shift (AV .5002).
- What the day established: the LMs miss no structure that raw-field trees can find (PR-6); the pool's +0.0012 over the best
  member is averaging of many independent estimates, including near-copies at rank corr .995-.9999 (dedup screen). A new
  member pays only if it is accurate *and* errs independently of ~60 public generative members; every own leg so far
  correlates ≥ .99 with them or is weak.
- Kaggle GPU: ~2.6 h used today (mix-p1 14 min, hyb-t4 2.6 h); ~6 h left before the weekly reset. Queues stall for >1 h:
  push a twin on the other accelerator and delete the loser.
- Next: daily harvest (new banks keep appearing; 3 sources/day so far); test-side K fix for future LM legs (next steps 0);
  finals by nested CV at the end (pool_v4 / pool_v5pf / later pools).

## Day 3 session (2026-12-09, 10:00 → 22:00)

LB 10:00: top 0.83945 (URAD, 12-01, unchanged), the public blends 0.83899-0.83922. Kaggle GPU weekly quota (30 h) is
**exhausted** (push refused) → GPU work runs locally at 50% duty (`MLM_DUTY=0.5`, ~88 W of 160 W) to stay clear of the
reboot trigger. Public read: mathsonchain's final pair CV 0.837477 (below our 0.837848).

**PR-7 (12-09 10:10, before any number): label-conditioned masked field transformer, PLL readout** (`src/mlm_leg.py`).
Every generative member of the pool (193 matching names; no masked / bidirectional / pseudo-likelihood member) is an
autoregressive chain. This leg is a bidirectional encoder over exact-value field tokens (values with count < 10 → quantile
bins; vocab 5.7k) + a label token, trained with an any-subset masking objective (45% single-field masks, 40% U(0,1)-rate
masks, 15% label-only; label also masked w.p. .25). Readouts: **pll** = Σ_j log P(x_j|x_−j,y=1) − log P(x_j|x_−j,y=0)
= 27·LLR(x) − Σ_j LLR(x_−j) (a different functional of the generative model than the chain-rule LLR), **direct** = label
masked, all fields visible. Arm: d256, 6 layers, 12 epochs, lr 1e-3, bs 1024, all fold-train rows, fixed epochs (no early
stopping). Instrument: fold-1 solo AUCs, then `fold_member_eval` inside pool_v6 (both readouts, and jointly).
**Bar:** fold-1 fold_member delta ≥ +0.00005 for either readout or jointly → keep the 5-fold run (already running) and
price at the pool (≥ +0.0001 submit; real-by-bootstrap ≥ +0.00005 → board candidate). Expectation: direct 0.834-0.836,
pll 0.830-0.835, maxcorr with the pool's members ~.97-.98, delta 0 to +0.00005. Prior 20%.

| Time | Run | Description | OOF AUC / result |
|---|---|---|---|
| 12-09 10:10 | harvest 5 (once per session): godofthunder2407 LightGBM ensemble (337 MB), georgymamarin 55-model update, jinusun credited partner files → `data/public_oof4/` | pool_v6 + lgbm_champion / lgbm_3_10000 (pool_lab, C .002) | solo .83609 / .83609, **+0.000002 / +0.000001 → null**. georgymamarin update = same member columns + a stack133 file (dropped as a stack); jinusun = submission files only |
| 12-09 11:00 | **PR-7 MLM leg, fold 1** (local RTX 2060 at 50% duty, d256 L6 ep12, 156 s/epoch, scoring 9 min) | direct **0.83231**, pll **0.75110** (corr .71) | fold_member in pool_v6: direct **−0.000003** (maxcorr .977), pll **−0.000064** (maxcorr .733), joint −0.000069 → **FAIL**. PLL = 27·LLR − Σ LLR(x_−j) cancels the evidence the correlated wellbeing scores share (each field is predictable from the others given y), so it is decorrelated but weak; the direct head of an any-subset MLM is a weak discriminative transformer. Bidirectional/pseudo-likelihood generative readouts closed. Run killed after fold 1 |


## Day 4 session (2026-12-10, 09:30 → 22:00)

Kaggle GPU quota still exhausted (weekly reset Saturday) → local RTX 2060 at 50% duty. The 12-09 `aot_leg.py` run never
produced output: its full-vocabulary head materialised [B, 27, V=5.7k] float32 logits and OOM'd on 6 GB. Fixed today
(per-field logits grouped by the field each position predicts; nothing of size V×B×27 exists any more).

**PR-8 (12-10 09:55, before any number): transductive any-order field-token LM** (`src/aot_leg.py`). Any-order causal
transformer over exact-value field tokens, label first, d256 L6, 14 epochs, lr 1e-3, bs 1024, all fold-train rows, K=16
random orders scored per row (readouts `mean` = mean over orders of LLR, `lse` = logsumexp-mixture over orders).
Arms (fold 1): **B `--unl`** = additionally trains on the 440k *unlabeled* rows (val fold + test) by the marginal
likelihood −log Σ_y π_y P(x|y) (bs_u 512 per step, λ_u 1, ramped over epoch 1); **A** = labeled rows only (control).
Rationale: every pool member (public and ours) learned from the same 700k labeled train rows; a generative model that
also fits the density of the rows it scores (val ↔ test symmetric, so the OOF is honest) carries information none of
them has — a difference in *kind* of information, not of model (lesson 7). Not positive-limited here (day 1) but
halving positives still costs 0.0006, so +63% rows (unlabeled) has room. Instrument: fold-1 solo AUC and
`fold_member_eval` inside pool_v6 (both readouts, jointly). **Bar:** B fold_member delta ≥ +0.00005 (best readout or
joint) → full 5-fold B leg, then the pool bar (≥ +0.0001 submit; real-by-bootstrap ≥ +0.00005 → board candidate).
Attribution: B − A solo. Expectation: A solo 0.8360-0.8368 (public any-order GenTFs 0.8362-0.8369), B − A +0.0000 to
+0.0003 (EM on a flexible model mostly sharpens self-consistency), pool delta 0 to +0.00005. Prior 20%.

| Time | Run | Description | OOF AUC / result |
|---|---|---|---|
| 12-10 09:50 | harvest 6 (once per session): dimitriostsiakoulias bank **v4** (new: m031 causal GRU, m034 causal LSTM, m035 causal perm7) → `data/public_oof5/dimi_v4`, `data/public_conv5/dimi_v4` | pool_v6 + each (pool_lab, C .002; base .837846) | solo .83479 / .83169 / .83576: **+0.000003 / +0.000001 / +0.000000**, jointly (mean) +0.000002 → **null**. Recurrent density members are absorbed by the transformer chains |
| 12-10 10:00 | screen: memorisation as a Hamming-kernel LLR vs the 5k original rows (`src/hamming_orig.py`; log Σ_{orig y=1} e^{β·matches} − log Σ_{orig y=0} e^{β·matches}) | train AUC β .5 **.680** → β 3 **.554**; nearest-original label difference .539 | signal *falls* as β moves toward exact copying → the generator does not copy original fragments by label; in pool_v6 dmax **+0.000003**, llr_b3 **+0.000001** → **null** |
| 12-10 11:50 | **PR-8 arm B (transductive), fold 1** (local 2060 at 50% duty, 426 s/epoch, 14 ep, K=16) | mean **0.83552** / lse 0.83549 (K1 .83422, K4 .83517) | fold_member in pool_v6 (fold-1 base .837280): mean **−0.000005**, lse +0.000001, joint −0.000007; maxcorr .989 → **FAIL** (bar +0.00005). Fitting the density of the scored rows does not decorrelate the member. Arm A (control) running for attribution |
| 12-10 12:10 | near-twin screen (`src/near_twins.py`: rows agreeing on ≥ 26 of 27 fields, hash per dropped field) | **0 rows** in train+test have a 26/27 twin | the generator's rows are high-entropy; no near-copy channel. ≥ 25/27 running |
| 12-10 12:55 | screen: original-only members (`src/orig_only.py`: LR / HGB / kNN fit on the 5k original rows only, no train labels) | train AUC .8193 / .8161 / .8141; in pool_v6 **−0.000000 / +0.000001 / −0.000002** | **null**: evidence from the original labels alone is absorbed (as s6e11's orig-only GPT-2 replicas e10-e120) |
| 12-10 13:20 | **PR-8 arm A (labeled only, control), fold 1** | mean **0.83539** / lse .83538 (K1 .83424, K4 .83512) | **B − A = +0.00013 ± 0.00017** (paired bootstrap sd), corr(A,B) .9957 = seed-level → transduction does nothing measurable even solo. PR-8 closed on both counts. (Note: s6e11 had already closed semi-supervised EM on 11-04 — grep prior logs first) |
| 12-10 15:10 | **S-3 per-member basis expansion** (114 generative raw columns; cached pool_v6, C .002) | sq **−0.000010** (boot sd .000004) / hinge **−0.000008** (sd .000010) | **FAIL**: rank-logit + raw (2 bases) already carry all per-member shape; more bases only add L2-shrunk noise. With s6e11's combiner closures the stacker axis is closed in input form too |
| 12-10 15:45 | **PR-9 order-averaging depth** (saved PR-8 fold-1 models rescored with 48 new orders) | B mean K16 .83552 / K32 .83556 / **K64 .83555**; A K16 .83539 / K64 .83542 | K64 − K16 **+0.00003** (bar +0.0002) → **FAIL**: order noise is spent by K16. Pool reads anyway: B K64 **−0.000003**, A+B (2 seeds × 64 orders, solo .83578) **−0.000001** → neither order depth nor seed bagging of an own generative member moves pool_v6 |
| 12-10 16:50 | harvest 6b: dariushafshar super-bank **v2** (341 members, updated 12-10; we had pooled v1 = 191 → the 154 members it aggregated on 12-08 were never priced) → `data/public_oof5/superbank_v2`, converted `data/public_conv5/superbank_v2` | 170 members have max rank-logit corr < .9999 with pool_v6; the 28 most distinct (corr .984-.998: monya1 pair-cross NN / SwiGLU / ResMLP / screened GA2Ms / pairte12 trees, abulrob NNs, goodpjw toktf_v2, zhurunda TabResNet, ...) priced **jointly** (`src/pool_add_joint.py`, rank-logit + raw) | C .002 **−0.000006** (boot sd .000003) / C .001 **−0.000002** → **null**; no pool_v7. Re-pull aggregated banks each harvest (they grow by absorbing others) |
| 12-10 17:45 | **SIM-1 ceiling simulation** (`src/sim_aot.py`: world sampled from the saved PR-8 B fold-1 AOT, 699,689 rows, y ~ Bern(.1779), fields in the FIXED csv order → exact Bayes in one pass; `src/sim_students.py`) | **Bayes 0.84134**; LGBM baseline recipe **0.83522** (real .83553); LR one-hot **0.83080** (real .83105) | the sim reproduces both real students to ≤ 0.0003 → a faithful lab at the student level. **Bayes − LGBM = 0.0061** vs real pool − LGBM = 0.0023 → up to ~0.0035 above pool_v6 *if* the real world matches (caveat below) |
| 12-10 17:50 | SIM-1 decomposition, fold 1 (`src/sim_oracle.py`) | Bayes .84224; LGBM on labels .83557 (corr with Bayes .978); **LGBM regressing the noise-free Bayes log-odds .83879** (corr .990, still improving at 3000 trees); LGBM on 50% of labels .83475 | gap 0.0067 = ~0.0032 label-noise estimation error (halving labels −0.0008, real −0.0006) + **≥ 0.0035 function class** (trees cannot represent the AR-transformer Bayes function even from a noise-free target). Caveat: the sim generator is a fitted model, so its Bayes includes its own fitting idiosyncrasies (unlearnable from samples), as the real GReaT generator has seed-specific ones → the reachable share is open; the AOT student (well-specified class) reads it |
| 12-10 18:35 | **SIM-1 well-specified student**: PR-8 AOT recipe (labeled, 14 ep, K=16) trained on the sim world, fold 1 (`AOT_SIM=sim_aot src/aot_leg.py`) | **0.83748** (K1 .83643 / K4 .83726); corr with Bayes .986, with sim LGBM .975; AOT + LGBM average **.83830** | even the correctly specified class sits **0.0048 below Bayes** (.84224) with 560k labels, and a 2-class average 0.0039 below → the gap is **shared estimation error from finite labels** (s6e11 SIM finding, again): no member/stacker lever can close it, which is why this week's levers all read ~1e-5. The sim favours the AOT class (+0.0019 over LGBM; on real data they tie at ~.8355) → a ceiling lab, not a recipe lab |
| 12-10 19:00 | SIM-2 stack of sim students (LGBM + LR + AOT, nested LR on fold 1) | **0.83841** vs Bayes .84224 | a heterogeneous 3-class stack still 0.0038 below Bayes |
| 12-10 19:45 | **SIM-1 seed pair**: 2nd AOT seed on the sim world, fold 1 | s1 **.83754**; corr(s0, s1) **.9981** vs corr(s, Bayes) **.986**; 2-seed average .83764 | **shared estimation error confirmed**: two seeds agree with each other far more than with Bayes, so averaging recovers +0.0001 of a 0.0046 gap. The ceiling is set by the shared 700k labels, not by model choice or member count |
| 12-10 19:40 | harvest 7 (evening): next2060 v2 (`realmlp_dec1_s42..s46`, RealMLP + first-decimal keys, solo .8367) → `data/public_conv5/next2060_v2` | 5 seeds jointly (rank + raw) in pool_v6 | **−0.000007** (boot sd .000002) → **null** |
| 12-10 20:05 | screen: "derived columns" (public EDA simarbirsinghsandhu: burnout / work-life = f(other columns) + noise) — label-free OLS residuals over train+test as extra LGBM inputs (`src/resid_screen.py`, baseline recipe, fold 1) | R² burnout .583 / WLB .506; LGBM raw **.83555** → +residuals **.83547** | **null**: the derived-column structure is real but the raw columns already carry it; no pool pricing needed |
| 12-10 20:08 | **SIM-3 pseudo-labels** (user idea: use a strong model's test predictions as extra training data; `src/sim_pseudo.py`, sim fold 1, LGBM baseline recipe) | teacher T .83557; **+300k rows soft-labelled by T .83569 (+0.00012)**; +300k TRUE labels .83583 (+0.00026); T+P avg .83575 | pseudo-labels recover ~half of what real extra labels give (soft targets are smoother than 0/1 labels); even real +54% data is worth only +0.00026 to one model → PR-10 on real data |
| 12-10 20:24 | **PR-10 fold-honest generative pseudo-label student**, fold 1 (`src/real_pseudo.py`; teacher = BPE LM fold-1 model's test predictions, mean p .184; inner-10% early stopping) | control LGBM **.83539** → student **.83599 (+0.00061 solo)**; fold_member in pool_v6: student **−0.000005** (maxcorr .9956), control −0.000001 | **FAIL** (bar +0.00003). Pseudo-labels transfer the teacher's knowledge into the student (5× the same-class SIM-3 gain), but the teacher is already a pool member, so the pool learns nothing new. A pseudo-label student can only add to a pool if its teacher holds information the pool lacks |
| 12-10 20:40 | **finals win-probability** (`src/finals_win.py`; pack proxy = max of super-bank v2 nested stack (.837696) and our public-only pool_v2; 300 stratified bootstrap draws of 240k OOF rows, paired) | P(beat pack): pool_v6 **.993** (+0.000099), v5pf .990, v4 .997; v6 tilted to own LMs w .1/.2/.35: .987/.960/.790; v6 pushed away from the pack w .5/1.0: .667/.013. Pairs with v6: P(max > pack) .993-.997, hedge ≤ 4.9e-6 (best v4 4.4e-6) | near-identical stacks have tiny *paired* private noise (sd 1-2e-5), so a +0.0001 real OOF edge over the public consensus wins ~99% of private draws → maximise OOF, do not decorrelate. **Finals: #1 pool_v6, #2 pool_v4** (both on the board; select manually) unless a later pool beats v6 |
| 12-10 | next step 0 (K=2 test vs K=4 val on our LM legs) re-examined | — | **moot**: a member's test file is the mean of its 5 fold models, so each test row averages 10 order draws over 5 models — less noisy than the single-model K=4 val score. Closed |

**S-3 (12-10 12:12, before any number): per-member basis expansion in the stacker** (`src/stack_basis.py`). `--rank_raw`
(rank-logit + raw log-odds = 2 bases per member) was the largest own gain (+0.000064). Closed in s6e11: L1/elastic-net,
non-negative, clustered, dispersion, region, GBDT-residual stackers — all *combiner* changes; a richer per-member
*input* basis was never tried. Arms on cached pool_v6 (C .002, nested 7/13/99), for the generative members' raw columns
only (name pattern; the family that carries the pool): **sq** = signed square r·|r|, **hinge** = tail hinges at the
OOF q05/q95. **Bar:** delta ≥ +0.00003 and ≥ 2 paired-bootstrap sd → adopt into pool_v7. Expectation: +0.00000…+0.00003
(rank_raw already gives the LR a scale; curvature is second order). Prior 15%.

**PR-9 (12-10 15:20, before any number): order-averaging depth of a generative member** (`src/aot_rescore.py`). Today's
AOT curve K1 .83424 → K4 .83512 → K16 .83552 is still rising; order noise is *within* a member, so pooling other members
cannot remove it (unlike seed/model noise). Rescore the saved PR-8 fold-1 models (A, B) with 48 new orders → K=64; read
the K16/32/64 curve and `fold_member_eval` of the K64 readouts and of their A+B average (2 seeds × 64 orders) inside pool_v6.
**Bar:** K64 − K16 ≥ +0.0002 solo **and** fold_member delta (best of A, B, A+B at K64) ≥ +0.00005 → a K≥64 multi-seed
AOT leg goes on the Kaggle queue for the GPU reset (5 folds × 2 seeds), and the BPE LM leg is rescored deeper.
Expectation: K64 +0.0001…+0.0002 over K16 (≈ 1/K decay), pool delta 0…+0.00003 (still maxcorr ~.99). Prior 15%.

### 12-10 hand-off (18:45)
- **No new best; nothing submitted today.** Best OOF stays **pool_v6 0.837848** (on the board with pool_v4 / pool_v5pf). LB
  09:45: ours 0.83897, top 0.83945 (URAD, 12-01), Alexander Biller 0.83922 (12-09); the public stacks cluster at 0.83898.
- Closed today (all against pre-registered bars or as screens): PR-8 transductive any-order LM (B −0.000005, B − A solo +0.00013 ±
  0.00017), PR-9 order depth K64 (+0.00003 solo; pool −0.000003, 2-seed −0.000001), S-3 per-member basis stacker (−0.000010 /
  −0.000008), harvest 6 (Dimitrios v4 GRU/LSTM/perm7 ≤ +0.000003) and 6b (super-bank v2, 28 most-distinct members jointly −0.000006 /
  −0.000002), original-only members (≤ +0.000001), Hamming-kernel memorisation (≤ +0.000003), near twins (none exist at ≥ 25/27 fields).
- **SIM-1 (the day's real finding):** a world sampled from our AOT reproduces the real LR/LGBM to ≤ 0.0003; its exact Bayes is 0.0061
  above LGBM, and even the well-specified student stays 0.0048 below Bayes → the headroom is estimation error that more members cannot
  remove. Expect the pool to move only by real *information*; harvesting keeps the pool level with the public, finals keep it robust.
- Already closed in s6e11, do not re-pitch (grep there first): semi-supervised EM, orig-only replica e10-e120, replica-init GReaT
  Storyteller, dropout ≠ 0.1, L1/enet/non-negative/clustered/dispersion/region/GBDT/pairwise stackers, meta reweighting.
- SIM-2 + seed pair (19:45): a 3-class stack stalls 0.0038 below Bayes, and two AOT seeds correlate .998 with each other vs .986
  with Bayes → the error is shared by every student trained on the same labels. Implication for the remaining 3 weeks: model-side
  levers (stronger GenTF, capacity, new classes) are bounded at ~1e-4 by construction; spend effort on (1) harvesting (keeps parity
  with the public pool), (2) finals robustness (two diverse finals, `select-finals`; E[max] hedge via `kaggle.compare`), and (3) only
  levers that bring *new information about the generator* (none found in days 1-4: original, test density, memorisation, twins all null).
- Kaggle GPU still exhausted; local GPU used at 50% duty all day without a reboot.

**PR-10 (12-10 20:12, before any number): fold-honest generative pseudo-label student** (`src/real_pseudo.py`). Per fold k:
teacher = our BPE LM's fold-k model (`_clm_first_ep8_first/f{k}_test.npy`, never saw fold k) labels the 299,867 test rows
(soft, p = sigmoid(log-odds)); student = LGBM baseline recipe on the training folds + the test rows twice (y=1 weight p, y=0
weight 1−p); control = same recipe without them; early stopping on an inner 10% of the training folds (never fold k).
SIM-3 measured +0.00012 for a same-class teacher; here the teacher is a different kind (generative), so the student is a tree
that carries LM knowledge. **Bar:** pool_v6 + student delta ≥ +0.00003 (and > 2 boot sd) → full leg with test predictions.
Expectation: student solo ≈ control + 0.0002…0.0005, pool delta 0…+0.00003. Prior 15%.

---

## Next steps (remove each item when implemented)

0. (closed 12-10, see Day 4) ~~**Test-side order noise in our LM legs**: lm_bpe_ep8/desc/asc were scored K=4 orders on val but K=2 on test, so
   our top-weighted member (pool_v5 weight .065 + .051 raw) is noisier on test than the stacker assumes — invisible in CV,
   costs private. Any future LM leg: `--k_test` ≥ `--k_val` and `--keep_models` (also enables a ceiling simulation:
   sample from the saved label-first LM, compare students to its exact Bayes posterior, measure the headroom).

1. Read the top public notebooks (`kaggle kernels pull`): asteriospanoras OOF bank,
   goodpjw2008 "265 OOF + GenTF bag", georgymamarin "16-model stack", lucifer19 "Generator
   sharpened every driver". Download their OOF banks to `data/public_oof/`.
2. Reverse-engineer the original's label rule (LR on the original rows: coefficients, logit
   link?) and use it as a base margin / offset (root lesson 15).
3. GReaT fingerprint (root lesson 14): GPT-2 token counts of the values, label-first prompt
   label rate. Then the label-first GPT-2 Storyteller leg; plan cloud GPU now.
4. Day-1 screens: adversarial validation, numeric-as-ID (monthly_income value counts / TE),
   per-class support zones (lesson 9b), exact-value tokens + digit features (lessons 15-17).
5. Original data in every model: append to fold training side with a tuned weight.

---

## Experiments log

| Date | Run | Description | OOF AUC |
|---|---|---|---|
| 2026-12-07 | lgbm_v1 | LGBM baseline, raw features (folds 0.8347-0.8360) | 0.83553 |
