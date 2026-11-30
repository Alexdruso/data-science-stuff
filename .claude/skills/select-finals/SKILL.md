---
name: select-finals
description: Select the final two Kaggle submissions at the end of a competition — rank candidates by CV (not public leaderboard), detect public-split overfit, and pick diverse finals. Use when asked to choose/select final submissions, e.g. "which two submissions should we select for s6e6?", "pick the finals", "the deadline is tomorrow, what do we submit?".
---

# Select the final submissions

Use this at competition end, when Kaggle asks for (usually) two finals. This decision is worth
real rank and is easy to get wrong by clicking the best public score. The playbook below is
distilled from s6e6, where it was the single decision that mattered: the tempting best-public
pick (0.97119) fell to the **worst** private transfer (0.97033), while the CV-vetted finals held
(0.97041 → 12th of 2,817, +395 places on the shakeup).

## Principles

1. **Rank candidates by OOF CV, not public LB.** On a dense leaderboard (dozens of teams per
   0.0001) the public split is a small noisy sample; near the top, public rank can be
   *anti-predictive* — the submissions that sit highest publicly are disproportionately the ones
   that overfit the public split, and they fall hardest on private.
2. **Know the overfit fingerprint.** A submission whose fitted post-processing
   (calibration, per-class threshold weights, blend weights re-tuned after seeing the LB) shows
   a *suspiciously small CV→LB gap* relative to its siblings has likely memorized the public
   split. Its public edge is in-sample; discount it.
3. **Pick two diverse finals**, not the two shiniest numbers — e.g. the stack/ensemble plus a
   structurally different runner-up (a GBDT stack vs an LR stack, or best single model). Two
   near-identical regenerations waste the second slot's hedge value. Price the hedge: Kaggle
   scores the better of the two, so B adds `E[max(A,B)] − E[A] = σφ(δ/σ) − δΦ(−δ/σ)`, where
   δ = OOF(A) − OOF(B) and σ = the paired-bootstrap sd of the OOF difference scaled to the
   private size (× √(n_train / n_private)). s6e11: a same-OOF pool built from a different member
   set was worth +0.000023; LB-style ladder steps and near-copies were worth ≤ +0.000001.
   Use `kaggle.compare.finals_hedge_value(y, a_oof, b_oof, n_private=...)`. Before trusting a
   candidate's hedge, run `kaggle.compare.oof_test_corr_drift({...oof}, {...test})`: a file whose
   rank correlation with the others *drops* from OOF to test is off-surface (its test side was
   built differently), so its OOF numbers do not transfer. s6e11 final day: a public "fortress"
   blend showed 5× the hedge of v14d_nz but drifted −.008 on test, so it was rejected.
4. **If forced to a single pick, prefer the ensemble/stack** over the best single model at a CV
   tie — it averages out per-model error and is the safer private-LB bet.
5. **Accept leaving a prettier public number on the table.** A ~0.0001 public sacrifice for a
   submission your CV trusts is the correct trade on a dense board.

## Steps

0. **Query the deadline at the source, before computing any margin.** Run
   `kaggle competitions list -s <id>` and read the deadline column (that call reads no scores,
   so it is compatible with an LB-blind protocol). Do **not** trust a date carried in
   `CLAUDE.md`, a notes file, or memory unless it records where it came from — an unsourced
   "~Aug 2" propagated through 22 days of s6e7 planning while the real deadline was Jul 31, and
   the "select finals ≥48 h early" margin that the whole endgame was scheduled around never
   existed. The Python API returns the same value with `tzinfo=None`, so the timezone is *not*
   established by it; Kaggle's convention is UTC, and you should act on the earlier reading.
   Correct every document that carries the wrong date, then plan backwards from the real one.
1. **Assemble the candidate table** from the run registry
   (`data_science_stuff.kaggle.registry.load_runs(RESULTS_DIR)` — or `cv_scores.csv` for older
   competitions) + the competition `CLAUDE.md` + `kaggle competitions submissions -c <id>`: for each candidate, OOF CV,
   public LB, and the CV→LB gap. Threshold-weight and cost-matrix candidates (outputs of
   `data_science_stuff.kaggle.decision`) carry post-hoc fitted parameters — flag them for the
   overfit check below.
2. **Flag overfit suspects**: candidates whose gap is an outlier (small) versus the batch,
   especially those with post-hoc fitted weights or many LB probes behind them.
3. **Rank by OOF CV** among the non-flagged candidates; break near-ties (within CV noise,
   ~1 fold-std) by preferring (a) ensembles/stacks over singles, (b) structural diversity
   between the two picks.
4. **Select on Kaggle only when the user confirms** the two picks. The selection is a manual
   click in the Kaggle UI and it is the only action that decides the competition — say so
   explicitly, with the real deadline from step 0, and confirm it has been done. With no
   explicit selection Kaggle auto-selects the best *public* score, which is precisely the
   public-overfit artifact this skill exists to avoid.
5. **Record the decision** in the competition `CLAUDE.md` (which two, why, what was rejected and
   why) — after the private LB lands, write the CV→public→private table into the log so the
   next competition's selection has evidence.

## Honest bookkeeping

Distinguish luck from skill when reporting the outcome: a favorable shakeup is luck; trusting
CV over the public score is the repeatable habit. Don't let a lucky jump (or an unlucky drop)
revise the process.
