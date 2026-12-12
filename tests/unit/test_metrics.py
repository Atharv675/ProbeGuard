"""Evaluation metrics: thresholds, rates, prevalence precision, bootstrap and Holm."""

from __future__ import annotations

import math

import numpy as np
import pytest

from probeguard.evaluation import metrics as mt


def test_threshold_at_fpr_never_exceeds_target() -> None:
    rng = np.random.default_rng(0)
    neg = rng.normal(size=1000)
    for fpr in (0.0, 0.001, 0.01, 0.1):
        t = mt.threshold_at_fpr(neg, fpr)
        assert (neg > t).mean() <= fpr + 1e-12
    assert (neg > mt.threshold_at_fpr(neg, 0.01)).sum() == 10  # exactly floor(fpr * n) flagged


def test_threshold_with_ties_is_conservative() -> None:
    neg = np.array([1.0] * 50 + [0.0] * 50)
    t = mt.threshold_at_fpr(neg, 0.01)  # cannot flag any tied 1.0 without exceeding 1%
    assert (neg > t).mean() == 0.0


def test_rates_and_auroc() -> None:
    y = np.array([1, 1, 1, 0, 0, 0, 0], dtype=bool)
    s = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.1, 0.0])
    r = mt.rates(y, s, 0.5)
    assert r["tpr"] == pytest.approx(2 / 3)
    assert r["fpr"] == pytest.approx(1 / 4)
    assert mt.auroc(y, s) == pytest.approx(11 / 12)  # 11 of 12 (pos, neg) pairs ordered
    assert math.isnan(mt.auroc(np.ones(3, bool), [0.1, 0.2, 0.3]))  # one class: undefined
    with pytest.raises(ValueError, match="NaN"):
        mt.auroc(y, [*s[:-1], np.nan])


def test_precision_at_prevalence() -> None:
    # 90% TPR, 1% FPR, 1% prevalence -> precision 0.009 / (0.009 + 0.0099) = 0.476
    assert mt.precision_at_prevalence(0.9, 0.01, 0.01) == pytest.approx(0.009 / 0.0189)
    assert mt.alerts_per_10k(0.9, 0.01, 0.01) == pytest.approx(10_000 * 0.0189)


def test_bootstrap_ci_covers_and_is_seeded() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(loc=2.0, size=400)
    a = mt.bootstrap_ci(lambda ix: float(x[ix].mean()), x.size, n_boot=300, seed=3)
    assert a == mt.bootstrap_ci(lambda ix: float(x[ix].mean()), x.size, n_boot=300, seed=3)
    assert a[1] < a[0] < a[2]
    assert a[1] < 2.0 < a[2]


def test_cluster_bootstrap_is_wider_for_duplicated_rows() -> None:
    rng = np.random.default_rng(2)
    base = rng.normal(size=50)
    x = np.repeat(base, 20)  # 50 clusters of 20 identical rows
    cl = np.repeat(np.arange(50), 20)
    _, lo_i, hi_i = mt.bootstrap_ci(lambda ix: float(x[ix].mean()), x.size, n_boot=300)
    _, lo_c, hi_c = mt.bootstrap_ci(lambda ix: float(x[ix].mean()), x.size, cl, n_boot=300)
    assert (hi_c - lo_c) > 2 * (hi_i - lo_i)  # iid resampling badly understates the CI


def test_holm() -> None:
    assert mt.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert mt.holm([0.5]) == [0.5]


def test_summary_fields() -> None:
    rng = np.random.default_rng(4)
    y = rng.random(300) < 0.3
    s = y + rng.normal(scale=0.8, size=300)
    out = mt.summary(y, s, {"1%": mt.threshold_at_fpr(s[~y], 0.01)}, n_boot=50)
    assert set(out) >= {"auroc", "pr_auc", "tpr@1%", "fpr@1%", "n_pos", "n_neg"}
    assert out["fpr@1%"][0] <= 0.01


def test_weighted_auroc_matches_sklearn_and_explicit_resample() -> None:
    rng = np.random.default_rng(3)
    y = rng.random(300) < 0.4
    s = np.round(rng.normal(size=300) + y, 1)  # rounding creates ties
    f = mt.WeightedAUROC(y, s)
    assert f(np.ones(300)) == pytest.approx(mt.auroc(y, s))
    w = rng.integers(0, 3, 300).astype(float)
    ix = np.repeat(np.arange(300), w.astype(int))
    assert f(w) == pytest.approx(mt.auroc(y[ix], s[ix]))
    assert np.isnan(f(np.where(y, 0.0, 1.0)))  # no positives left


def test_cluster_weights_move_clusters_together() -> None:
    cl = np.array(["a", "a", "b", "c", "c", "c"])
    w = mt.cluster_weights(cl, n_boot=50, seed=1)
    assert w.shape == (50, 6)
    assert (w[:, 0] == w[:, 1]).all()
    assert (w[:, 3] == w[:, 5]).all()
    assert (w[:, [0, 2, 3]].sum(1) == 3).all()  # 3 clusters drawn per resample
    assert np.array_equal(w, mt.cluster_weights(cl, n_boot=50, seed=1))


def test_seed_mean_ci_and_weighted_mean() -> None:
    flags = np.array([1, 0, 1, 1], dtype=bool)
    assert mt.weighted_mean(flags, np.array([1.0, 1.0, 0.0, 2.0])) == pytest.approx(0.75)
    w = mt.cluster_weights(np.arange(4), n_boot=200, seed=0)
    r = mt.seed_mean_ci([lambda w_: mt.weighted_mean(flags, w_), lambda w_: 0.5], 4, w)
    assert r["value"] == pytest.approx((0.75 + 0.5) / 2)
    assert r["lo"] <= r["value"] <= r["hi"]
    assert r["seed_sd"] > 0
