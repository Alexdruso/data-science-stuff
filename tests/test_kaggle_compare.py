"""Tests for data_science_stuff.kaggle.compare."""

import math
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from sklearn.metrics import roc_auc_score

from data_science_stuff.kaggle.compare import (
    finals_hedge_value,
    honest_blend_delta,
    honest_blend_score,
    oof_test_corr_drift,
    paired_seed_deltas,
)


def test_paired_seed_deltas_pairs_on_shared_seeds_only() -> None:
    scores = {
        "base": {1: 0.900, 2: 0.910, 3: 0.920},
        "good": {1: 0.902, 2: 0.913, 3: 0.921},
        "partial": {2: 0.905, 9: 0.999},
        "disjoint": {7: 0.95},
    }
    out = paired_seed_deltas(scores, "base")
    rows = out.to_dict("index")
    assert rows["good"]["n_seeds"] == 3
    assert rows["good"]["delta"] == pytest.approx(0.002)
    assert rows["good"]["t"] > 0
    assert rows["partial"]["n_seeds"] == 1
    assert rows["partial"]["delta"] == pytest.approx(-0.005)
    assert math.isnan(rows["partial"]["sd_delta"])
    assert math.isnan(rows["disjoint"]["delta"])
    assert math.isnan(rows["base"]["delta"])
    assert out.index[0] == "good"  # sorted best first


def test_paired_seed_deltas_unknown_baseline() -> None:
    with pytest.raises(KeyError):
        paired_seed_deltas({"a": {1: 0.5}}, "b")


_Arr = NDArray[Any]


def _toy(seed: int = 0) -> "tuple[_Arr, _Arr, _Arr, _Arr]":
    rng = np.random.default_rng(seed)
    n = 4000
    y = rng.integers(0, 2, n)
    signal = y + rng.normal(0, 1.0, n)
    base = signal + rng.normal(0, 1.0, n)
    informative = signal + rng.normal(0, 1.0, n)  # independent noise: helps
    noise = rng.normal(0, 1.0, n)  # no information
    return y, base, informative, noise


def test_honest_blend_rewards_information_not_noise() -> None:
    y, base, informative, noise = _toy()
    solo = roc_auc_score(y, base)
    good = honest_blend_score(y, base, informative, seeds=(0, 1))
    bad = honest_blend_score(y, base, noise, seeds=(0, 1))
    assert good.score > solo + 0.01
    assert all(0.3 <= w <= 0.7 for w in good.weights)
    assert bad.score <= solo + 0.002
    assert len(good.half_scores) == 4


def test_honest_blend_delta_sign() -> None:
    y, base, informative, noise = _toy(1)
    assert honest_blend_delta(y, base, informative, noise) > 0.01
    assert honest_blend_delta(y, base, noise, informative) < -0.01


def test_finals_hedge_value_identical_files_have_no_hedge() -> None:
    rng = np.random.default_rng(0)
    y = (rng.random(4000) < 0.1).astype(int)
    a = y + rng.normal(0, 1.5, len(y))
    out = finals_hedge_value(y, a, a.copy(), n_private=1000, n_boot=20)
    assert out.delta == 0.0
    assert out.sd_private == 0.0
    assert out.hedge == 0.0


def test_finals_hedge_value_decorrelated_equal_mean_has_positive_hedge() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(6000) < 0.1).astype(int)
    a = y + rng.normal(0, 1.5, len(y))
    b = y + rng.normal(0, 1.5, len(y))
    near = a + rng.normal(0, 0.05, len(y))
    far = finals_hedge_value(y, a, b, n_private=3000, n_boot=30)
    close = finals_hedge_value(y, a, near, n_private=3000, n_boot=30)
    assert far.hedge > 0
    assert far.sd_private > close.sd_private
    assert far.hedge > close.hedge
    # E[max(A,B)] - E[A] is never below max(delta, 0)
    assert far.hedge >= max(far.delta, 0.0) - 1e-12


def test_oof_test_corr_drift_flags_off_surface_file() -> None:
    rng = np.random.default_rng(2)
    s_oof, s_test = rng.normal(size=3000), rng.normal(size=2000)
    oof = {k: s_oof + rng.normal(0, 0.3, 3000) for k in ("a", "b", "c")}
    test = {k: s_test + rng.normal(0, 0.3, 2000) for k in ("a", "b")}
    test["c"] = s_test + rng.normal(0, 1.0, 2000)  # built differently on test
    out = oof_test_corr_drift(oof, test)
    assert list(out.columns) == ["a", "b", "corr_oof", "corr_test", "drift"]
    assert len(out) == 3
    worst = out.iloc[0]
    assert "c" in (worst["a"], worst["b"])
    assert worst["drift"] < -0.1
    ok = out[(out["a"] == "a") & (out["b"] == "b")].iloc[0]
    assert abs(ok["drift"]) < 0.02
