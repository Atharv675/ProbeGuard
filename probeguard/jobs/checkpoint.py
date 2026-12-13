"""Atomic, checksummed checkpoints: ``ckpt_000040.json`` = {step, sha256, payload}.

Written to a temp file, fsynced and renamed, so a killed session never leaves a half-written
checkpoint that looks valid; a corrupt file (bad checksum) is skipped and the previous one is
used. Only the newest ``keep`` checkpoints are kept. Payloads must be JSON and must not hold a
plaintext suffix (``probeguard.suffixes``): the attack stores ``suffix_enc``.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from pathlib import Path
from typing import Any

from probeguard.jobs.state import write_json_atomic
from probeguard.suffixes import assert_no_plaintext

_NAME = re.compile(r"^ckpt_(\d{6})\.json$")


def _digest(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def save(ckpt_dir: Path, step: int, payload: dict[str, Any], keep: int = 3) -> Path:
    assert_no_plaintext(payload, "checkpoint")
    path = ckpt_dir / f"ckpt_{step:06d}.json"
    write_json_atomic(path, {"step": step, "sha256": _digest(payload), "payload": payload})
    for old in list_steps(ckpt_dir)[:-keep]:
        (ckpt_dir / f"ckpt_{old:06d}.json").unlink(missing_ok=True)
    return path


def list_steps(ckpt_dir: Path) -> list[int]:
    if not ckpt_dir.is_dir():
        return []
    steps = [int(m.group(1)) for p in ckpt_dir.iterdir() if (m := _NAME.match(p.name))]
    return sorted(steps)


def latest(ckpt_dir: Path) -> tuple[int, dict[str, Any]] | None:
    """Newest checkpoint whose checksum verifies, or None."""
    for step in reversed(list_steps(ckpt_dir)):
        path = ckpt_dir / f"ckpt_{step:06d}.json"
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            ok = obj.get("step") == step and obj.get("sha256") == _digest(obj.get("payload"))
        except (OSError, json.JSONDecodeError):
            ok = False
        if ok:
            return step, obj["payload"]
        warnings.warn(f"skipping corrupt checkpoint {path}", stacklevel=2)
    return None
