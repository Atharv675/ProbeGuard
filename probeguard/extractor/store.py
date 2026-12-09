"""Read cached activations: ``after`` per example, ``before`` per task, ``delta = after - before``.

Shards may sit in several roots (one per Kaggle session download). Each id must appear in
exactly one complete shard; duplicates (e.g. the calibration slice re-extracted in the main
run) are resolved to the first root given.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from probeguard.extractor import shards

Loc = tuple[Path, int]  # (npz path, row)


class ActivationStore:
    def __init__(self, roots: Sequence[Path], plan_examples: pd.DataFrame) -> None:
        self.roots = [Path(r) for r in roots]
        self.layers: list[int] | None = None
        self._ex: dict[str, Loc] = {}
        self._tk: dict[str, Loc] = {}
        for kind, idx in (("example", self._ex), ("task", self._tk)):
            for side in shards.iter_sidecars(self.roots, kind):
                meta = shards.read_meta(side)
                if self.layers is None:
                    self.layers = list(meta.layers)
                elif list(meta.layers) != self.layers:
                    raise ValueError(f"{side}: layers {meta.layers} differ from {self.layers}")
                npz = side.with_suffix(".npz")
                for row, i in enumerate(meta.ids):
                    idx.setdefault(i, (npz, row))
        self.task_of: dict[str, str] = dict(
            zip(plan_examples["id"], plan_examples["task_key"], strict=True)
        )

    @property
    def example_ids(self) -> set[str]:
        return set(self._ex)

    @property
    def task_keys(self) -> set[str]:
        return set(self._tk)

    def _gather(
        self, idx: dict[str, Loc], keys: Sequence[str], layers: Sequence[int] | None
    ) -> Any:
        if self.layers is None:
            raise LookupError("no shards found")
        cols = [self.layers.index(i) for i in (layers if layers is not None else self.layers)]
        missing = [k for k in keys if k not in idx]
        if missing:
            raise KeyError(f"{len(missing)} ids have no activations, e.g. {missing[:3]}")
        by_file: dict[Path, list[tuple[int, int]]] = defaultdict(list)
        for pos, k in enumerate(keys):
            npz, row = idx[k]
            by_file[npz].append((pos, row))
        out: npt.NDArray[np.float32] | None = None
        for npz, pairs in by_file.items():
            _, states = shards.read_shard(npz)
            rows = [r for _, r in pairs]
            block = states[rows][:, cols, :].astype(np.float32)
            if out is None:
                out = np.zeros((len(keys), len(cols), states.shape[2]), np.float32)
            out[[p for p, _ in pairs]] = block
        if out is None:
            hidden = 0
            out = np.zeros((0, len(cols), hidden), np.float32)
        return out

    def after(
        self, ids: Sequence[str], layers: Sequence[int] | None = None
    ) -> npt.NDArray[np.float32]:
        arr: npt.NDArray[np.float32] = self._gather(self._ex, ids, layers)
        return arr

    def before(
        self, task_keys: Sequence[str], layers: Sequence[int] | None = None
    ) -> npt.NDArray[np.float32]:
        arr: npt.NDArray[np.float32] = self._gather(self._tk, task_keys, layers)
        return arr

    def delta(
        self, ids: Sequence[str], layers: Sequence[int] | None = None
    ) -> npt.NDArray[np.float32]:
        """TaskTracker feature: [n, layers, hidden] = after(example) - before(its task)."""
        return self.after(ids, layers) - self.before([self.task_of[i] for i in ids], layers)
