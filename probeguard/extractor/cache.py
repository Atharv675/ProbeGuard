"""Fast per-layer activation cache: one pass over the .npz shards -> memory-mappable .npy files.

The shards (one file = 2,000 examples x 17 layers x 3,072) must be read whole, so loading ONE
layer for probe training would read all 33 GB. The cache rewrites them once, per layer:

    <cache>/<chunk>/after_L{layer}.npy    [n_examples, hidden] float16   (row order: ids.parquet)
    <cache>/<chunk>/before_L{layer}.npy   [n_tasks, hidden]    float16   (row order: tasks.parquet)
    <cache>/<chunk>/manifest.json         layers, sizes, source shards + their sha256 (written last)

A chunk is one plan's sessions (``main``, ``topup``). ``FeatureCache`` reads any set of chunks and
computes the TaskTracker feature delta = after(example) - before(its task) in RAM; a task cached in
another chunk is found there (top-up examples reuse main-plan tasks).

The build writes into ``<chunk>.tmp`` and renames it at the end, so a half-built cache is never
used; an interrupted build simply starts again.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from probeguard.extractor import shards

F32 = npt.NDArray[np.float32]


def build(roots: Sequence[Path], out: Path, log_every: int = 10) -> dict[str, Any]:
    """Rewrite every complete shard under ``roots`` into per-layer .npy files at ``out``."""
    out = Path(out)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    t0 = time.monotonic()
    summary: dict[str, Any] = {"roots": [str(r) for r in roots], "kinds": {}}
    layers: list[int] | None = None
    hidden = 0
    for kind, prefix, key in (("task", "before", "task_key"), ("example", "after", "id")):
        sides = list(shards.iter_sidecars(roots, kind))
        metas = [shards.read_meta(s) for s in sides]
        if not metas:
            raise FileNotFoundError(f"no complete {kind} shards under {roots}")
        for m in metas:
            if layers is None:
                layers, hidden = list(m.layers), int(m.hidden)
            if list(m.layers) != layers or int(m.hidden) != hidden:
                raise ValueError(f"{m.kind} shard {m.shard_id}: layers/hidden differ")
        assert layers is not None
        ids = [i for m in metas for i in m.ids]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate {kind} ids across shards: pass one plan's sessions only")
        mm = {
            lay: np.lib.format.open_memmap(
                tmp / f"{prefix}_L{lay}.npy", mode="w+", dtype=np.float16, shape=(len(ids), hidden)
            )
            for lay in layers
        }
        row = 0
        for k, side in enumerate(sides):
            got, states = shards.read_shard(side.with_suffix(".npz"))
            if got != metas[k].ids:
                raise ValueError(f"{side}: ids in the .npz differ from the sidecar")
            n = len(got)
            for j, lay in enumerate(layers):
                mm[lay][row : row + n] = states[:, j, :]
            row += n
            if log_every and (k + 1) % log_every == 0:
                print(f"[cache] {kind} {k + 1}/{len(sides)} shards, {time.monotonic() - t0:.0f}s")
        for lay in layers:
            mm[lay].flush()
        mm.clear()  # drop every memmap reference: Windows cannot rename a folder with open maps
        gc.collect()
        pd.DataFrame({key: ids, "row": np.arange(len(ids))}).to_parquet(
            tmp / ("tasks.parquet" if kind == "task" else "ids.parquet"), index=False
        )
        summary["kinds"][kind] = {
            "n": len(ids),
            "shards": [
                {"path": str(s.with_suffix(".npz")), "sha256": m.sha256}
                for s, m in zip(sides, metas, strict=True)
            ],
        }
    summary.update(
        layers=layers,
        hidden=hidden,
        model_id=metas[0].model_id,
        revision=metas[0].revision,
        format_id=metas[0].format_id,
        seconds=round(time.monotonic() - t0, 1),
    )
    (tmp / "manifest.json").write_text(json.dumps(summary, indent=2), "utf-8")
    if out.exists():
        shutil.rmtree(out)
    os.replace(tmp, out)
    return summary


class FeatureCache:
    """Per-layer reads from one or more cache chunks; ``task_of`` maps example id -> task_key."""

    def __init__(self, chunks: Sequence[Path], task_of: dict[str, str]) -> None:
        self.chunks = [Path(c) for c in chunks]
        self.task_of = task_of
        self.manifests = [json.loads((c / "manifest.json").read_text("utf-8")) for c in self.chunks]
        first = self.manifests[0]
        for m in self.manifests[1:]:
            for f in ("layers", "hidden", "model_id", "revision", "format_id"):
                if m[f] != first[f]:
                    raise ValueError(f"cache chunks disagree on {f}")
        self.layers: list[int] = list(first["layers"])
        self.hidden: int = int(first["hidden"])
        self._ex = self._index("ids.parquet", "id")
        self._tk = self._index("tasks.parquet", "task_key")

    def _index(self, name: str, key: str) -> pd.DataFrame:
        parts = []
        for c, path in enumerate(self.chunks):
            df = pd.read_parquet(path / name)
            parts.append(df.assign(chunk=c))
        idx = pd.concat(parts, ignore_index=True)
        # A later chunk (e.g. topup re-extraction of rows whose text changed) overrides an
        # earlier one: pass chunks oldest first.
        return idx.drop_duplicates(key, keep="last").set_index(key)

    @property
    def ids(self) -> list[str]:
        return list(self._ex.index)

    def has(self, ids: Sequence[str]) -> npt.NDArray[np.bool_]:
        """True where the example AND its task are cached (delta computable)."""
        ex_ok = pd.Index(ids).isin(self._ex.index)
        tk = [self.task_of.get(i, "") for i in ids]
        return np.asarray(ex_ok & pd.Index(tk).isin(self._tk.index))

    def _read(self, idx: pd.DataFrame, keys: Sequence[str], prefix: str, layer: int) -> F32:
        if layer not in self.layers:
            raise KeyError(f"layer {layer} not cached (have {self.layers})")
        loc = idx.loc[list(keys)]  # KeyError on any missing key
        out = np.empty((len(keys), self.hidden), np.float32)
        pos = np.arange(len(keys))
        for c, grp in loc.assign(pos=pos).groupby("chunk"):
            arr = np.load(self.chunks[int(c)] / f"{prefix}_L{layer}.npy", mmap_mode="r")
            order = np.argsort(grp["row"].to_numpy())  # sorted reads are much faster on HDD
            rows = grp["row"].to_numpy()[order]
            out[grp["pos"].to_numpy()[order]] = arr[rows].astype(np.float32)
        return out

    def after(self, layer: int, ids: Sequence[str]) -> F32:
        return self._read(self._ex, ids, "after", layer)

    def before(self, layer: int, task_keys: Sequence[str]) -> F32:
        return self._read(self._tk, task_keys, "before", layer)

    def delta(self, layer: int, ids: Sequence[str]) -> F32:
        """TaskTracker feature [n, hidden] = after(example) - before(its task), float32."""
        return self.after(layer, ids) - self.before(layer, [self.task_of[i] for i in ids])
