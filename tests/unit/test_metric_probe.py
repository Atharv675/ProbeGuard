"""Metric-learning probe and multi-layer ensembles (Phase 3, T4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from probeguard.probes import ensembles, linear, metric  # noqa: E402

CFG = metric.MetricConfig(hidden=32, embed=8, batch=32, epochs=8)


def _toy(n: int = 400, d: int = 16, seed: int = 0):  # type: ignore[no-untyped-def]
    """Attack rows move the 'after' state away from their task along one direction."""
    rng = np.random.default_rng(seed)
    tasks = rng.normal(size=(40, d)).astype(np.float32)
    task_idx = rng.integers(0, 40, size=n).astype(np.int64)
    y = rng.random(n) < 0.5
    after = tasks[task_idx] + 0.3 * rng.normal(size=(n, d)).astype(np.float32)
    after[y, 0] += 3.0
    return after.astype(np.float32), tasks, task_idx, y


def test_stats_match_numpy_without_copy() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=(50, 4)).astype(np.float32)
    b = rng.normal(size=(7, 4)).astype(np.float32)
    mean, sd = metric._stats(a, b, chunk=8)
    both = np.concatenate([a, b]).astype(np.float64)
    assert np.allclose(mean, both.mean(0), atol=1e-5)
    assert np.allclose(sd, both.std(0), atol=1e-5)


def test_fit_separates_attacks_and_is_seeded(tmp_path: Path) -> None:
    after, tasks, task_idx, y = _toy()
    m, info = metric.fit(after, tasks, task_idx, y, CFG, seed=0)
    s = metric.score(m, after, tasks, task_idx)
    assert s.shape == (len(y),)
    assert np.isfinite(s).all()
    assert s[y].mean() > s[~y].mean()
    from probeguard.evaluation import metrics as mt

    assert mt.auroc(y, s) > 0.9
    assert info["n_pos"] == int(y.sum())
    assert len(info["history"]) == CFG.epochs
    m2, _ = metric.fit(after, tasks, task_idx, y, CFG, seed=0)
    assert np.allclose(s, metric.score(m2, after, tasks, task_idx))
    p = tmp_path / "m.npz"
    metric.save(p, m)
    assert np.allclose(s, metric.score(metric.load(p, CFG), after, tasks, task_idx))


def test_score_uses_each_rows_own_task() -> None:
    after, tasks, task_idx, y = _toy(n=60)
    m, _ = metric.fit(after, tasks, task_idx, y, CFG, seed=0)
    same = metric.score(m, tasks[task_idx], tasks, task_idx)
    assert np.allclose(same, 0.0, atol=1e-5)  # after == own task state -> zero drift


def test_fit_rejects_one_class() -> None:
    after, tasks, task_idx, _ = _toy(n=20)
    with pytest.raises(ValueError, match="both"):
        metric.fit(after, tasks, task_idx, np.zeros(20, bool), CFG, seed=0)


def test_ensemble_ref_rows_set_the_scale() -> None:
    s = np.array([0.0, 2.0, 4.0, 100.0])
    ref = np.array([True, True, True, False])
    e = linear.ensemble([s], ref=ref)
    assert np.allclose(e[:3], (s[:3] - 2.0) / np.std(s[:3]))  # the outlier row does not shift it


def test_ensemble_build_reads_layers_and_checks_rows(tmp_path: Path) -> None:
    ids = [f"r{i}" for i in range(6)]
    for x, mult in ((7, 1.0), (15, 5.0)):
        pd.DataFrame({"id": ids, "score": mult * np.arange(6.0)}).to_parquet(
            tmp_path / f"probe_matched_L{x}_s0.parquet", index=False
        )
    out = ensembles.build(tmp_path, ["r0", "r1", "r2"], "matched", 0, (7, 15))
    assert list(out["id"]) == ids
    z = (np.arange(6.0) - 1.0) / np.std([0.0, 1.0, 2.0])
    assert np.allclose(out["score"], z)
    pd.DataFrame({"id": ids[:5], "score": np.zeros(5)}).to_parquet(
        tmp_path / "probe_matched_L23_s0.parquet", index=False
    )
    with pytest.raises(ValueError, match="different rows"):
        ensembles.build(tmp_path, ["r0"], "matched", 0, (7, 23))
    assert ensembles.layer_sets([0, 1, 7])["all"] == (1, 7)
