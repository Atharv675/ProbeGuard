"""Tiny stand-ins for three packages the TaskTracker notebooks import but we do not install.

* ``wget.download(url, out)``  -> urllib download
* ``requests.get(url)``        -> urllib GET returning ``status_code`` / ``json()`` / ``content``
* ``datasets.load_dataset(id)`` -> reads the Hub's auto-converted Parquet files
  (``refs/convert/parquet`` branch) through ``huggingface_hub``, lazily per split.

Correctness is not assumed: every TaskTracker example carries a SHA-256 hash of the final prompt,
and the regeneration asserts it, so any difference in rows or row order fails loudly.
"""

from __future__ import annotations

import json
import sys
import types
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_UA = {"User-Agent": "probeguard-research/0.1"}


# --------------------------------------------------------------------------- wget
def wget_download(url: str, out: str | None = None) -> str:
    target = out or url.rsplit("/", 1)[-1]
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=300) as r, open(target, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    return target


# --------------------------------------------------------------------------- requests
class _Response:
    def __init__(self, status_code: int, content: bytes) -> None:
        self.status_code = status_code
        self.content = content

    def json(self) -> Any:
        return json.loads(self.content)


def requests_get(url: str, **_: Any) -> _Response:
    req = urllib.request.Request(url, headers=_UA)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return _Response(r.status, r.read())
    except urllib.error.HTTPError as e:
        return _Response(e.code, b"")


# --------------------------------------------------------------------------- datasets
class Split:
    """Rows of one split; supports iteration, ``len``, ``split[i]`` and ``split["column"]``."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, str):
            return [row[key] for row in self._rows]
        return self._rows[key]


class LazyDatasetDict:
    def __init__(self, repo_id: str, files_by_split: dict[str, list[str]]) -> None:
        self.repo_id = repo_id
        self._files = files_by_split
        self._cache: dict[str, Split] = {}

    def keys(self) -> list[str]:
        return list(self._files)

    def __getitem__(self, split: str) -> Split:
        if split not in self._cache:
            import pyarrow.parquet as pq
            from huggingface_hub import hf_hub_download

            rows: list[dict[str, Any]] = []
            for fname in sorted(self._files[split]):
                path = hf_hub_download(
                    self.repo_id, fname, repo_type="dataset", revision="refs/convert/parquet"
                )
                rows.extend(pq.read_table(path).to_pylist())
            self._cache[split] = Split(rows)
        return self._cache[split]


def parquet_files_by_split(files: list[str], config: str | None = None) -> dict[str, list[str]]:
    """Group ``<config>/<split>/NNNN.parquet`` paths by split, for one config."""
    parquet = [f for f in files if f.endswith(".parquet")]
    configs = sorted({f.split("/")[0] for f in parquet})
    if not configs:
        raise FileNotFoundError("no parquet files on refs/convert/parquet")
    chosen = config or ("default" if "default" in configs else configs[0])
    out: dict[str, list[str]] = {}
    for f in parquet:
        parts = f.split("/")
        if parts[0] != chosen or len(parts) < 3:
            continue
        out.setdefault(parts[1], []).append(f)
    return out


def load_dataset(repo_id: str, config: str | None = None, **_: Any) -> LazyDatasetDict:
    from huggingface_hub import HfApi

    files = HfApi().list_repo_files(repo_id, repo_type="dataset", revision="refs/convert/parquet")
    return LazyDatasetDict(repo_id, parquet_files_by_split(files, config))


# --------------------------------------------------------------------------- install
def install() -> None:
    """Register the shims as ``wget``, ``requests`` and ``datasets`` in ``sys.modules``."""
    table: dict[str, dict[str, object]] = {
        "wget": {"download": wget_download},
        "requests": {"get": requests_get},
        "datasets": {"load_dataset": load_dataset},
    }
    for name, attrs in table.items():
        mod = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        sys.modules[name] = mod
