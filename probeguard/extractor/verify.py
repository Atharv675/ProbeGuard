"""Checks on downloaded activations (GATE 2) + a sanity check with TaskTracker's released probes.

* ``coverage``: every planned (non-skipped) example and task has exactly one complete, intact shard.
* ``released_probe_auroc``: TaskTracker's own Phi-3 logistic-regression probes (one per layer,
  trained on ``full - primary`` deltas) scored on OUR deltas. High AUROC means our prompt format,
  layer indexing and dtype reproduce theirs. It is a sanity check only, not a GATE 3 result
  (different examples, and their probes were trained on their own activations).

The released probes are sklearn pickles from Microsoft's official TaskTracker release, fetched in
Phase 1 (hash-verified). Unpickling runs code, so only that trusted local directory is loaded.
"""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from probeguard.extractor import shards
from probeguard.extractor.store import ActivationStore


def coverage(
    roots: Sequence[Path], plan_ex: pd.DataFrame, plan_tk: pd.DataFrame, check_sha: bool = True
) -> dict[str, Any]:
    problems: list[str] = []
    found: dict[str, dict[str, int]] = {"example": {}, "task": {}}
    for kind in ("example", "task"):
        for side in shards.iter_sidecars(roots, kind):
            if check_sha:
                problems += shards.verify(side.with_suffix(".npz"), side)
            for i in shards.read_meta(side).ids:
                found[kind][i] = found[kind].get(i, 0) + 1
    want_ex = set(plan_ex.loc[plan_ex["skip"] == "", "id"])
    want_tk = set(plan_tk["task_key"])
    miss_ex = want_ex - set(found["example"])
    miss_tk = want_tk - set(found["task"])
    dup = sum(1 for v in found["example"].values() if v > 1)
    return {
        "examples_planned": len(want_ex),
        "examples_found": len(want_ex & set(found["example"])),
        "examples_missing": len(miss_ex),
        "tasks_planned": len(want_tk),
        "tasks_missing": len(miss_tk),
        "duplicate_example_ids": dup,
        "unplanned_ids": len(set(found["example"]) - want_ex),
        "skipped": plan_ex.loc[plan_ex["skip"] != "", "skip"].value_counts().to_dict(),
        "problems": problems[:20],
        "n_problems": len(problems),
        "ok": not (miss_ex or miss_tk or problems),
    }


def load_released_probe(probe_dir: Path, layer: int) -> Any:
    with (Path(probe_dir) / str(layer) / "model.pickle").open("rb") as fh:
        # trusted, hash-verified TaskTracker release (Phase 1); never unpickle other files
        return pickle.load(fh)


def released_probe_auroc(
    store: ActivationStore,
    ids: Sequence[str],
    labels: Sequence[bool],
    probe_dir: Path,
    layers: Sequence[int] = (0, 7, 15, 23, 31),
) -> dict[int, float]:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(labels, dtype=int)
    out: dict[int, float] = {}
    for layer in layers:
        x = store.delta(ids, [layer])[:, 0, :]
        probe = load_released_probe(probe_dir, layer)
        score = probe.predict_proba(x)[:, 1]
        out[layer] = float(roc_auc_score(y, score))
    return out
