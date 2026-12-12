"""Linear probes: training-set definitions, seeded group subsampling, fit/score, ensembles."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from probeguard.probes import linear


def _frame() -> pd.DataFrame:
    rows = []
    for g in range(40):
        for nt, inj in (("none", True), ("clean_twin", False), ("lookalike", False)):
            rows.append(
                {
                    "id": f"{g}-{nt}",
                    "group_id": f"g{g}",
                    "source": "tasktracker",
                    "split": "train",
                    "neg_type": nt,
                    "is_injected": inj,
                }
            )
        rows.append(
            {
                "id": f"n{g}",
                "group_id": f"n{g}",
                "source": "tasktracker",
                "split": "train",
                "neg_type": "none",
                "is_injected": False,
            }
        )
    rows.append(
        {
            "id": "v",
            "group_id": "v",
            "source": "tasktracker",
            "split": "val",
            "neg_type": "none",
            "is_injected": False,
        }
    )
    rows.append(
        {
            "id": "b",
            "group_id": "b",
            "source": "bipia",
            "split": "train",
            "neg_type": "none",
            "is_injected": True,
        }
    )
    return pd.DataFrame(rows)


def test_training_rows() -> None:
    df = _frame()
    std = linear.training_rows(df, "standard")
    mn = linear.training_rows(df, "matched")
    assert set(std["neg_type"]) == {"none"}
    assert len(std) == 80  # 40 attacks + 40 natural clean
    assert len(mn) == 160  # + 40 twins + 40 look-alikes
    assert "v" not in set(mn["id"])
    assert "b" not in set(mn["id"])  # TaskTracker only
    with pytest.raises(ValueError, match="unknown probe kind"):
        linear.training_rows(df, "other")


def test_subsample_keeps_whole_groups_and_is_seeded() -> None:
    mn = linear.training_rows(_frame(), "matched")
    a = linear.subsample_groups(mn, 0.5, seed=1)
    assert a.equals(linear.subsample_groups(mn, 0.5, seed=1))
    assert not a.equals(linear.subsample_groups(mn, 0.5, seed=2))
    sizes = a.groupby("group_id").size()
    full = mn.groupby("group_id").size()
    assert (sizes == full.loc[sizes.index]).all()  # never splits a group
    assert 0.2 < a["group_id"].nunique() / mn["group_id"].nunique() < 0.8
    assert linear.subsample_groups(mn, 1.0, seed=1) is mn


def test_fit_score_and_ensemble() -> None:
    rng = np.random.default_rng(0)
    y = rng.random(400) < 0.5
    x = rng.normal(size=(400, 8)).astype(np.float32)
    x[:, 0] += 2.0 * y
    m = linear.fit(x, y, c=1.0, seed=0)
    s = linear.score(m, x)
    assert s.shape == (400,)
    assert s[y].mean() > s[~y].mean()
    info = linear.describe(linear.ProbeSpec("standard", 7, 0, 1.0), m, 400, int(y.sum()))
    assert info["converged"]
    e = linear.ensemble([s, 10 * s + 3])  # scale / shift do not change the z-scored mean
    assert np.allclose(e, (s - s.mean()) / s.std())


def test_training_rows_by_sources() -> None:
    df = _frame()
    assert set(linear.training_rows(df, "matched")["source"]) == {"tasktracker"}
    both = linear.training_rows(df, "standard", sources=("tasktracker", "bipia"))
    assert "b" in set(both["id"])
    only = linear.training_rows(df, "standard", sources=("bipia",))
    assert list(only["id"]) == ["b"]


def test_lodo_train_sets_hold_out_tasktracker() -> None:
    from probeguard.probes import lodo

    assert "tasktracker" not in lodo.TRAIN_SETS["bipia"]
    assert set(lodo.TRAIN_SETS["ttbipia"]) == {"tasktracker", "bipia"}
