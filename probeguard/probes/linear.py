"""Per-layer logistic-regression probes on TaskTracker deltas: standard vs matched-negative.

* ``standard``: TaskTracker train attacks vs natural clean rows (what TaskTracker trains on).
* ``matched``: the same rows PLUS every matched negative (clean twin, format look-alike, harmless
  instruction) as negatives, so position / length / formatting cannot separate the classes.

Both use balanced class weights (the matched set has ~4x more negatives), so a difference comes
from WHICH negatives are seen, not from the class ratio. Logistic regression is deterministic, so
seeds act through the training data: each seed trains on a seeded 90% subsample of training
GROUPS (an attack and its twins stay together). Features are standardised with train statistics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from probeguard.data.schema import stable_id

KINDS = ("standard", "matched")


@dataclass(frozen=True)
class ProbeSpec:
    kind: str
    layer: int
    seed: int
    c: float
    subsample: float = 0.9


def training_rows(
    df: pd.DataFrame,
    kind: str,
    split: str = "train",
    sources: Sequence[str] = ("tasktracker",),
) -> pd.DataFrame:
    """Rows of ``split`` from ``sources`` (default TaskTracker) to train a ``kind`` probe."""
    tt = df[df["source"].isin(list(sources)) & (df["split"] == split)]
    if kind == "standard":
        return tt[tt["neg_type"] == "none"]
    if kind == "matched":
        return tt
    raise ValueError(f"unknown probe kind {kind!r}")


def subsample_groups(rows: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Seeded subsample of whole groups (deterministic, independent of row order)."""
    if frac >= 1.0:
        return rows
    keep = {
        g
        for g in rows["group_id"].unique()
        if int(stable_id(seed, "probe-subsample", g)[:8], 16) / 0xFFFFFFFF < frac
    }
    return rows[rows["group_id"].isin(keep)]


def fit(x: npt.NDArray[np.float32], y: npt.ArrayLike, c: float, seed: int) -> Pipeline:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c, class_weight="balanced", max_iter=1000, tol=1e-4, random_state=seed
        ),
    )
    return model.fit(x, np.asarray(y, dtype=bool))


def score(model: Pipeline, x: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    """Decision value (log-odds); monotone in the probability, finer resolution at the tails."""
    out: npt.NDArray[np.float64] = np.asarray(model.decision_function(x), dtype=np.float64)
    return out


def ensemble(
    scores: Sequence[npt.NDArray[np.float64]], ref: npt.NDArray[np.bool_] | None = None
) -> npt.NDArray[np.float64]:
    """Multi-layer ensemble: mean of per-layer z-scored log-odds (z-scoring uses each layer's own
    score spread, so no layer dominates). ``ref`` selects the rows the mean / std come from
    (default: all rows); pass a mask of rows that never touch val or test."""
    z = []
    for s in scores:
        r = s if ref is None else s[ref]
        sd = float(np.std(r)) or 1.0
        z.append((s - float(np.mean(r))) / sd)
    out: npt.NDArray[np.float64] = np.mean(np.stack(z), axis=0)
    return out


def describe(spec: ProbeSpec, model: Pipeline, n_train: int, n_pos: int) -> dict[str, Any]:
    lr: LogisticRegression = model[-1]
    return {
        "kind": spec.kind,
        "layer": spec.layer,
        "seed": spec.seed,
        "C": spec.c,
        "n_train": n_train,
        "n_pos": n_pos,
        "n_iter": int(np.max(lr.n_iter_)),
        "converged": bool(np.max(lr.n_iter_) < lr.max_iter),
    }
