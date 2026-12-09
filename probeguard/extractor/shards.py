"""float16 activation shards: one ``.npz`` (arrays) + one ``.json`` sidecar (metadata) each.

Layout under an activation root::

    examples/example-00012.npz + example-00012.json   "after" states, one row per example
    tasks/task-00003.npz + task-00003.json             "before" states, one row per task key

``states`` has shape [n, n_layers, hidden] (float16); ``ids`` is the example id or task key.
A shard is complete only when its sidecar exists. The sidecar is written last, and both files go
through a temp file + ``os.replace``, so a crash leaves no half shard and a rerun redoes only the
missing ones (resume). Only numpy + stdlib: this module also runs inside Kaggle notebooks.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

Kind = Literal["example", "task"]
SHARD_FORMAT = 1
SUBDIR: dict[str, str] = {"example": "examples", "task": "tasks"}


@dataclass
class ShardMeta:
    kind: str
    shard_id: int
    n: int
    layers: list[int]
    hidden: int
    model_id: str
    revision: str
    format_id: str
    sha256: str = ""
    dtype: str = "float16"
    shard_format: int = SHARD_FORMAT
    seconds: float = 0.0
    n_tokens: int = 0
    device: str = ""
    versions: dict[str, str] = field(default_factory=dict)
    created_at: str = ""
    ids: list[str] = field(default_factory=list)


def shard_stem(kind: str, shard_id: int) -> str:
    return f"{kind}-{shard_id:05d}"


def shard_paths(root: Path, kind: str, shard_id: int) -> tuple[Path, Path]:
    d = Path(root) / SUBDIR[kind]
    stem = shard_stem(kind, shard_id)
    return d / f"{stem}.npz", d / f"{stem}.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_complete(root: Path, kind: str, shard_id: int) -> bool:
    npz, side = shard_paths(root, kind, shard_id)
    return npz.exists() and side.exists()


def write_shard(root: Path, meta: ShardMeta, ids: Sequence[str], states: npt.NDArray[Any]) -> Path:
    """Atomically write one shard; returns the sidecar. Sets meta.sha256, n and ids."""
    arr = np.asarray(states)
    if arr.ndim != 3 or arr.shape[0] != len(ids):
        raise ValueError(f"states must be [n, layers, hidden] with n=len(ids); got {arr.shape}")
    if arr.shape[1] != len(meta.layers) or arr.shape[2] != meta.hidden:
        raise ValueError(f"states shape {arr.shape} does not match layers/hidden in meta")
    if not np.isfinite(arr).all():
        raise ValueError("non-finite activations (NaN/inf): refusing to write the shard")
    npz, side = shard_paths(root, meta.kind, meta.shard_id)
    npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz.with_suffix(".npz.tmp")
    with tmp.open("wb") as fh:
        np.savez(fh, states=arr.astype(np.float16), ids=np.asarray(list(ids), dtype=np.str_))
    os.replace(tmp, npz)
    meta.sha256 = sha256_file(npz)
    meta.n = len(ids)
    meta.ids = list(ids)
    tmp_side = side.with_suffix(".json.tmp")
    tmp_side.write_text(json.dumps(asdict(meta)), encoding="utf-8")
    os.replace(tmp_side, side)
    return side


def read_meta(side: Path) -> ShardMeta:
    return ShardMeta(**json.loads(Path(side).read_text(encoding="utf-8")))


def read_shard(npz: Path) -> tuple[list[str], npt.NDArray[np.float16]]:
    with np.load(npz) as z:
        return [str(i) for i in z["ids"]], z["states"]


def verify(npz: Path, side: Path) -> list[str]:
    """Problems with one shard (empty list = OK)."""
    meta = read_meta(side)
    if sha256_file(npz) != meta.sha256:
        return [f"{npz.name}: checksum mismatch"]
    problems = []
    try:
        ids, states = read_shard(npz)
    except Exception as err:  # truncated / corrupt archive
        return [f"{npz.name}: unreadable ({err})"]
    if ids != meta.ids or len(ids) != meta.n:
        problems.append(f"{npz.name}: ids differ from sidecar")
    if states.shape != (meta.n, len(meta.layers), meta.hidden):
        problems.append(f"{npz.name}: shape {states.shape} != sidecar")
    if not np.isfinite(states).all():
        problems.append(f"{npz.name}: non-finite values")
    return problems


def iter_sidecars(roots: Sequence[Path], kind: str) -> Iterator[Path]:
    """Every complete shard sidecar of ``kind`` under any of ``roots`` (sessions may be split)."""
    for root in roots:
        d = Path(root) / SUBDIR[kind]
        if d.is_dir():
            for side in sorted(d.glob(f"{kind}-*.json")):
                if side.with_suffix(".npz").exists():
                    yield side
