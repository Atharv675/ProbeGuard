"""Checks on downloaded activations (GATE 2) + a sanity check with TaskTracker's released probes.

* ``coverage``: every planned (non-skipped) example and task has exactly one complete, intact shard.
* ``released_probe_auroc``: TaskTracker's own Phi-3 logistic-regression probes (one per layer,
  trained on ``full - primary`` deltas) scored on OUR deltas. High AUROC means our prompt format,
  layer indexing and dtype reproduce theirs. It is a sanity check only, not a GATE 3 result
  (different examples, and their probes were trained on their own activations).

The released probes are sklearn pickles from Microsoft's official TaskTracker release, fetched in
Phase 1. Unpickling runs code, so a file is loaded only if its sha256 matches the value pinned in
``configs/extract_phi3.yaml`` (``released_probes.sha256``).
"""

from __future__ import annotations

import hashlib
import pickle
from collections.abc import Mapping, Sequence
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
        "ok": not (miss_ex or miss_tk or problems or dup or set(found["example"]) - want_ex),
    }


def probe_sample(cand: pd.DataFrame, labels: pd.Series, n: int, seed: int) -> list[str]:
    """Seeded sample of ``n`` candidate ids (columns ``id``, ``shard_id``) with both labels.

    Whole shards are drawn in a seeded random order until there are ``n`` rows and both
    classes, so the check reads a few shards instead of all of them; then ``n`` rows are
    drawn at random from those shards. (Taking the first ``n`` ids in sorted order is wrong:
    ids sort by source/label prefix, so the sample can hold a single class.)
    """
    rng = np.random.default_rng(seed)
    cand = cand[cand["id"].isin(labels.index)]
    shard_ids = rng.permutation(cand["shard_id"].drop_duplicates().to_numpy(copy=True))
    taken: list[pd.DataFrame] = []
    rows = 0
    classes: set[bool] = set()
    for s in shard_ids:
        part = cand[cand["shard_id"] == s]
        taken.append(part)
        rows += len(part)
        classes |= set(labels.loc[part["id"]].astype(bool).tolist())
        if rows >= n and len(classes) == 2:
            break
    pool = pd.concat(taken)["id"].to_numpy() if taken else np.array([], dtype=object)
    pick = rng.choice(pool, size=min(n, len(pool)), replace=False) if len(pool) else pool
    return sorted(str(i) for i in pick)


def load_released_probe(probe_dir: Path, layer: int, sha256: Mapping[int, str]) -> Any:
    path = Path(probe_dir) / str(layer) / "model.pickle"
    data = path.read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if sha256.get(layer) != got:
        raise ValueError(f"{path}: sha256 {got} is not the pinned value; refusing to unpickle")
    return pickle.loads(data)  # pinned TaskTracker release: hash checked above


def released_probe_auroc(
    store: ActivationStore,
    ids: Sequence[str],
    labels: Sequence[bool],
    probe_dir: Path,
    sha256: Mapping[int, str],
) -> dict[int, float]:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(labels, dtype=int)
    if len(set(y.tolist())) < 2:
        raise ValueError("released-probe check needs both classes in the sample")
    layers = sorted(sha256)
    # one pass over the shards for all layers (shards are whole-file .npz reads)
    xs = store.delta(ids, list(layers))
    out: dict[int, float] = {}
    for j, layer in enumerate(layers):
        x = xs[:, j, :]
        probe = load_released_probe(probe_dir, layer, sha256)
        score = probe.predict_proba(x)[:, 1]
        out[layer] = float(roc_auc_score(y, score))
    return out
