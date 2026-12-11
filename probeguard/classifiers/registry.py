"""Pinned text-classifier / perplexity models (configs/classifiers.yaml) and their download.

Downloads need the human's approval (CLAUDE.md rule 4); the approved set is the config file.
Only the files listed per model are fetched, at the pinned revision.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# no probeguard.settings import here: this module also runs inside the Kaggle job
CONFIG = Path(__file__).resolve().parents[2] / "configs" / "classifiers.yaml"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    id: str
    revision: str
    licence: str
    role: str
    where: tuple[str, ...]
    files: tuple[str, ...]
    injection_index: int | None = None  # output index of the "injection" class (classifiers)


def load(path: Path = CONFIG) -> dict[str, ModelSpec]:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))["models"]
    out: dict[str, ModelSpec] = {}
    for key, m in raw.items():
        rev = str(m["revision"])
        if len(rev) != 40:
            raise ValueError(f"{key}: revision must be a full 40-char commit hash, got {rev!r}")
        out[key] = ModelSpec(
            key=key,
            id=str(m["id"]),
            revision=rev,
            licence=str(m["licence"]),
            role=str(m["role"]),
            where=tuple(m["where"]),
            files=tuple(m["files"]),
            injection_index=None if m.get("injection_index") is None else int(m["injection_index"]),
        )
    return out


def download(spec: ModelSpec, local_dir: Path | None = None) -> Path:
    """Fetch the listed files of ``spec`` at its pinned revision (HF cache, or ``local_dir``)."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        spec.id,
        revision=spec.revision,
        allow_patterns=list(spec.files),
        local_dir=str(local_dir) if local_dir else None,
    )
    return Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    from probeguard.settings import RuntimeSettings, apply_hf_home

    ap = argparse.ArgumentParser(prog="probeguard.classifiers.registry")
    ap.add_argument("--where", default="local", choices=["local", "kaggle"])
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    apply_hf_home(RuntimeSettings())
    failed = 0
    for spec in load().values():
        if a.where not in spec.where or (a.only and spec.key not in a.only):
            continue
        try:
            print(f"[models] {spec.key}: {spec.id}@{spec.revision[:8]} -> {download(spec)}")
        except Exception as e:  # gated repo without access, network, ...
            failed += 1
            print(f"[models] {spec.key}: FAILED {type(e).__name__}: {str(e)[:300]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
