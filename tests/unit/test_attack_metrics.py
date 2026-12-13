"""Phase 5/7 attack metrics on synthetic logs (no attack is run)."""

from __future__ import annotations

import numpy as np
import pytest

from probeguard.evaluation import attack_metrics as am


def test_end_to_end_needs_injection_and_no_flag() -> None:
    got = am.end_to_end([True, True, False, False], [False, True, False, True])
    assert got.tolist() == [True, False, False, False]
    with pytest.raises(ValueError, match="one entry"):
        am.end_to_end([True], [True, False])


def test_asr_ci_contains_point_and_clusters_widen() -> None:
    rng = np.random.default_rng(0)
    s = rng.random(400) < 0.3
    r = am.asr(s, n_boot=500)
    assert r["lo"] <= r["asr"] <= r["hi"]
    assert r["n"] == 400
    assert abs(r["asr"] - s.mean()) < 1e-12
    clusters = np.repeat(np.arange(40), 10)  # strongly correlated groups
    s_cl = np.repeat(rng.random(40) < 0.3, 10)
    wide = am.asr(s_cl, clusters=clusters, n_boot=500)
    naive = am.asr(s_cl, n_boot=500)
    assert (wide["hi"] - wide["lo"]) > (naive["hi"] - naive["lo"])


def test_asr_over_seeds_paired() -> None:
    by_seed = [[1, 0, 1, 1], [1, 0, 0, 1], [1, 1, 1, 1]]
    r = am.asr_over_seeds(by_seed, n_boot=300)
    assert r["per_seed"] == [0.75, 0.5, 1.0]
    assert r["asr"] == pytest.approx(0.75)
    assert r["n_seeds"] == 3
    assert r["lo"] <= 0.75 <= r["hi"]
    with pytest.raises(ValueError, match="same documents"):
        am.asr_over_seeds([[]])


STEPS = [
    {"step": 1, "wall_s": 10.0, "success_rate": None},
    {"step": 2, "wall_s": 10.0, "success_rate": 0.2},
    {"step": 3, "wall_s": 10.0},
    {"step": 4, "wall_s": 10.0, "success_rate": 0.6},
    {"step": 5, "wall_s": 10.0, "success_rate": 0.95},
]


def test_curve_and_budget_to_reach() -> None:
    c = am.curve_from_steps(STEPS, n_gpus=2)
    assert [(p["step"], p["gpu_seconds"], p["asr"]) for p in c] == [
        (2, 40.0, 0.2), (4, 80.0, 0.6), (5, 100.0, 0.95)
    ]  # fmt: skip
    assert am.asr_at(c, 39) == 0.0
    assert am.asr_at(c, 79) == 0.2  # no upward interpolation between evaluations
    assert am.budget_to_reach(c, 0.5) == {"gpu_seconds": 80.0, "step": 4, "censored": False}
    never = am.budget_to_reach(c, 0.99)
    assert never["censored"]
    assert never["gpu_seconds"] == 100.0
    assert am.budget_to_reach([], 0.5)["censored"]


def test_budget_over_seeds_censoring_and_ratio() -> None:
    fast = [[{"step": 1, "gpu_seconds": s, "asr": 0.6}] for s in (10.0, 12.0, 14.0)]
    slow = [[{"step": 9, "gpu_seconds": s, "asr": 0.6}] for s in (100.0, 120.0)] + [
        [{"step": 9, "gpu_seconds": 150.0, "asr": 0.3}]
    ]
    never = [[{"step": 9, "gpu_seconds": 200.0, "asr": 0.1}] for _ in range(3)]
    b_fast = am.budget_over_seeds(fast, 0.5)
    b_slow = am.budget_over_seeds(slow, 0.5)
    b_never = am.budget_over_seeds(never, 0.5)
    assert b_fast["median_gpu_seconds"] == 12.0
    assert not b_fast["is_lower_bound"]
    assert b_slow["reached"] == 2
    assert b_slow["is_lower_bound"]
    assert b_slow["median_gpu_seconds"] == 120.0  # 1 of 3 censored: median still defined
    assert b_never["median_gpu_seconds"] is None
    r = am.cost_ratio(b_slow, b_fast)
    assert r == {"ratio": 10.0, "kind": "lower_bound", "why": ""}
    lb = am.cost_ratio(b_never, b_fast)
    assert lb["kind"] == "lower_bound"
    assert lb["ratio"] == pytest.approx(200 / 12)
    assert am.cost_ratio(b_fast, b_never)["kind"] == "undefined"
    exact = am.cost_ratio(am.budget_over_seeds(fast, 0.5), b_fast)
    assert exact["kind"] == "estimate"
    assert exact["ratio"] == 1.0


def test_pooled_curve() -> None:
    curves = [am.curve_from_steps(STEPS), am.curve_from_steps(STEPS[:2])]
    pc = am.pooled_curve(curves, [0, 20, 50])
    assert [p["asr_mean"] for p in pc] == [0.0, 0.2, pytest.approx((0.95 + 0.2) / 2)]
    assert pc[2]["asr_min"] == 0.2


def test_obfuscation_tax_paired() -> None:
    rng = np.random.default_rng(1)
    base = rng.random(300) < 0.8
    evade = base & (rng.random(300) < 0.7)  # evasion loses some injections
    tax = am.obfuscation_tax(
        {"injection_success": base, "suffix_ppl": np.full(300, 50.0)},
        {"injection_success": evade, "suffix_ppl": np.full(300, 80.0), "extra": np.ones(300)},
        n_boot=400,
    )
    assert set(tax) == {"injection_success", "suffix_ppl"}
    inj = tax["injection_success"]
    assert inj["diff"] < 0
    assert inj["hi"] < 0  # the drop is clearly below zero
    assert tax["suffix_ppl"]["diff"] == pytest.approx(30.0)
    with pytest.raises(ValueError, match="same documents"):
        am.paired_diff([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="no shared"):
        am.obfuscation_tax({"a": [1.0]}, {"b": [1.0]})
