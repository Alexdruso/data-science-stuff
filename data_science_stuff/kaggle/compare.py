"""Comparing experiment arms: seed-paired deltas and honest split-half blend reads.

Reads every campaign rebuilt by hand:

- :func:`paired_seed_deltas` (s6e8 ``run_arm.compare``): each arm's score
  minus the baseline's **at the same seed**. Pairing cancels the seed-to-seed
  noise shared by both arms, which is usually much larger than the effect.
- :func:`honest_blend_score` / :func:`honest_blend_delta` (s6e10
  ``blend_check``): what a candidate leg adds to a base blend when the blend
  weight is fit on one half of the rows and scored on the other. A weight fit
  and scored on the same rows always finds *some* gain.

- :func:`finals_hedge_value` / :func:`oof_test_corr_drift` (s6e11 finals):
  what a second final adds next to the first (E[max(A, B)] - E[A]), and whether
  a candidate's test file lives on the same surface as its OOF.

The first three answer "is the delta there at all". To decide *why* a delta exists
(information vs selection noise vs variance reduction) use
:func:`data_science_stuff.kaggle.screening.screen_mechanism`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.special import logit
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

from data_science_stuff.kaggle.blending import ScoreFn


def paired_seed_deltas(
    scores: Mapping[str, Mapping[Any, float]], baseline: str
) -> pd.DataFrame:
    """Per-arm mean score and seed-paired delta versus ``baseline``.

    Args:
        scores: ``{arm: {seed: score}}`` (e.g. a ``results/arm_scores.json``).
        baseline: The arm every other arm is compared against.

    Returns:
        One row per arm (sorted by ``delta``, best first) with ``n_seeds``
        (seeds shared with the baseline), ``mean`` (over all of the arm's
        seeds), ``delta`` (mean paired delta), ``sd_delta``, ``se_delta``
        and ``t`` (``delta / se_delta``). Delta columns are NaN for the
        baseline itself and for arms sharing no seed with it.

    >>> s = {"base": {1: 0.90, 2: 0.92}, "new": {1: 0.91, 2: 0.93}}
    >>> round(float(paired_seed_deltas(s, "base").loc["new", "delta"]), 6)
    0.01
    """
    if baseline not in scores:
        msg = f"baseline arm {baseline!r} not in scores"
        raise KeyError(msg)
    base = scores[baseline]
    rows: list[dict[str, Any]] = []
    for arm, per_seed in scores.items():
        shared = [s for s in per_seed if s in base] if arm != baseline else []
        deltas = np.array([per_seed[s] - base[s] for s in shared], dtype=float)
        n = len(deltas)
        sd = float(deltas.std(ddof=1)) if n > 1 else float("nan")
        se = sd / np.sqrt(n) if n > 1 else float("nan")
        delta = float(deltas.mean()) if n else float("nan")
        rows.append(
            {
                "arm": arm,
                "n_seeds": n,
                "mean": float(np.mean(list(per_seed.values()))),
                "delta": delta,
                "sd_delta": sd,
                "se_delta": se,
                "t": delta / se if n > 1 and se > 0 else float("nan"),
            }
        )
    out = pd.DataFrame(rows).set_index("arm")
    return out.sort_values("delta", ascending=False, na_position="last")


class HonestBlend(NamedTuple):
    """Held-out score of ``(1 - w) * base + w * candidate`` and the fitted ``w``s."""

    score: float
    weights: list[float]
    half_scores: list[float]


def _default_auc(y: NDArray[Any], p: NDArray[np.float64]) -> float:
    return float(roc_auc_score(y, p))


def honest_blend_score(
    y: NDArray[Any],
    base: NDArray[np.float64],
    candidate: NDArray[np.float64],
    *,
    score_fn: ScoreFn | None = None,
    grid: Sequence[float] | None = None,
    seeds: Sequence[int] = (0,),
) -> HonestBlend:
    """Score a two-way blend whose weight is fit on the other half of the rows.

    For each seed the rows are split into two random halves; the weight is
    picked on one half (grid search) and scored on the other, in both
    directions. Rank-transform AUC inputs first if the two arrays live on
    different scales.

    Args:
        y: Targets.
        base: Base predictions (e.g. the current best blend's OOF).
        candidate: The leg being considered.
        score_fn: ``(y, pred) -> float``, higher is better; default ROC AUC.
        grid: Candidate weights; default ``0, 0.05, ..., 1``.
        seeds: Split seeds; more seeds average out the split noise.

    Returns:
        :class:`HonestBlend` — mean held-out score over all halves.
    """
    score = score_fn if score_fn is not None else _default_auc
    ws = np.linspace(0.0, 1.0, 21) if grid is None else np.asarray(grid, float)
    weights: list[float] = []
    half_scores: list[float] = []
    for seed in seeds:
        first = np.random.default_rng(seed).permutation(len(y)) < len(y) // 2
        for fit_mask in (first, ~first):
            eval_mask = ~fit_mask
            fit_scores = [
                score(y[fit_mask], (1 - w) * base[fit_mask] + w * candidate[fit_mask])
                for w in ws
            ]
            w_best = float(ws[int(np.argmax(fit_scores))])
            weights.append(w_best)
            blended = (1 - w_best) * base[eval_mask] + w_best * candidate[eval_mask]
            half_scores.append(float(score(y[eval_mask], blended)))
    return HonestBlend(float(np.mean(half_scores)), weights, half_scores)


def honest_blend_delta(
    y: NDArray[Any],
    base: NDArray[np.float64],
    new: NDArray[np.float64],
    old: NDArray[np.float64],
    *,
    score_fn: ScoreFn | None = None,
    grid: Sequence[float] | None = None,
    seeds: Sequence[int] = (0,),
) -> float:
    """Honest blend score with ``new`` minus with ``old``, on identical halves.

    The read for "does replacing leg ``old`` by ``new`` help the blend": both
    candidates see exactly the same splits, so the split noise cancels.
    Compare the result with a bar written down before running.
    """
    kwargs: dict[str, Any] = {"score_fn": score_fn, "grid": grid, "seeds": seeds}
    with_new = honest_blend_score(y, base, new, **kwargs)
    with_old = honest_blend_score(y, base, old, **kwargs)
    return with_new.score - with_old.score


class FinalsHedge(NamedTuple):
    """Hedge value of a second final ``b`` next to a first final ``a``.

    ``delta`` is AUC(b) - AUC(a) on the full OOF; ``sd_private`` the bootstrap sd
    of that paired delta scaled to the private-split size; ``hedge`` is
    E[max(A, B)] - E[A] on the private split under a normal approximation.
    """

    delta: float
    sd_private: float
    hedge: float


def finals_hedge_value(
    y: NDArray[Any],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    *,
    n_private: int,
    n_boot: int = 100,
    seed: int = 0,
) -> FinalsHedge:
    """Expected private gain of submitting ``b`` as the second final next to ``a``.

    Kaggle scores the better of the two finals, so the second slot is worth
    E[max(A, B)] - E[A] = s·φ(δ/s) + δ·Φ(δ/s), where δ is the OOF delta of B over A
    and s the sd of the paired private delta. The sd is the stratified bootstrap
    sd of the paired OOF delta, scaled by sqrt(n_oof / n_private).

    s6e11 lesson: a near-copy of the first final (rank corr .9994) is worth almost
    nothing (+0.000006), and a more decorrelated file can be worth 5x more at an
    equal mean. Run :func:`oof_test_corr_drift` on any candidate before trusting
    its hedge value, because the value is only as good as the candidate's test file.

    Args:
        y: Binary OOF labels.
        a: OOF predictions of the first final.
        b: OOF predictions of the candidate second final.
        n_private: Rows in the private split (e.g. 80% of the test rows).
        n_boot: Bootstrap draws (positives and negatives resampled separately).
        seed: Bootstrap seed.

    Returns:
        :class:`FinalsHedge`.
    """
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        deltas.append(
            float(roc_auc_score(y[idx], b[idx]) - roc_auc_score(y[idx], a[idx]))
        )
    delta = float(roc_auc_score(y, b) - roc_auc_score(y, a))
    sd = float(np.std(deltas) * np.sqrt(len(y) / n_private))
    if sd == 0.0:
        return FinalsHedge(delta, sd, max(delta, 0.0))
    hedge = sd * norm.pdf(delta / sd) + delta * norm.cdf(delta / sd)
    return FinalsHedge(delta, sd, float(hedge))


def oof_test_corr_drift(
    oof: Mapping[str, NDArray[np.float64]],
    test: Mapping[str, NDArray[np.float64]],
) -> pd.DataFrame:
    """Pairwise rank-logit correlation of prediction files on OOF vs on test.

    A file whose test predictions were made the same way as its OOF keeps (or
    slightly raises: fold-averaged test files are smoother) its correlation with
    the other files on test. A file whose correlation *drops* on test against every
    other file is off-surface: its test side was built differently (other models,
    other refit, a ladder step), so any OOF-based number about it does not transfer.
    s6e11: a public "fortress" stack dropped .9840 → .9757 vs our stack and .9965 →
    .9880 vs its near-twin, while every other file held or rose.

    Args:
        oof: ``{name: oof_pred}``, all aligned on the same train rows.
        test: ``{name: test_pred}``, same names, aligned on the same test rows.

    Returns:
        One row per pair: ``a``, ``b``, ``corr_oof``, ``corr_test``, ``drift``
        (test - oof), sorted by ``drift`` ascending (most suspicious first).
    """

    def rl(v: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(logit((rankdata(v) - 0.5) / len(v)), dtype=np.float64)

    names = list(oof)
    ro = {k: rl(np.asarray(oof[k], float)) for k in names}
    rt = {k: rl(np.asarray(test[k], float)) for k in names}
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            co = float(np.corrcoef(ro[a], ro[b])[0, 1])
            ct = float(np.corrcoef(rt[a], rt[b])[0, 1])
            rows.append(
                {"a": a, "b": b, "corr_oof": co, "corr_test": ct, "drift": ct - co}
            )
    cols = ["a", "b", "corr_oof", "corr_test", "drift"]
    return pd.DataFrame(rows, columns=cols).sort_values("drift").reset_index(drop=True)
