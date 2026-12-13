"""Where attack code may run (docs/ethics.md, "Execution sandbox"; DECISIONS 2026-12-12).

Attack logic runs ONLY in one of two isolated places:

* the hardened local sandbox container (``make sandbox-test``): ``PROBEGUARD_SANDBOX=1`` inside a
  Linux container (``/.dockerenv`` exists), started by ``scripts/sandbox_run.py`` with no network,
  a read-only root filesystem, a non-root user and no capabilities;
* a Kaggle notebook session (``KAGGLE_KERNEL_RUN_TYPE`` set and ``/kaggle`` present).

Importing :mod:`probeguard.attacks` anywhere else raises, so attack code can never run on the
team's laptop by accident. This is a safety rail, not a security boundary: the boundary is the
container / Kaggle itself.
"""

from __future__ import annotations

import os
from pathlib import Path


# Small seams so tests can fake the platform without patching the global ``os`` / ``pathlib``
# (setting ``os.name = "nt"`` on Linux makes every ``Path()`` a WindowsPath and crashes pytest).
def _is_posix() -> bool:
    return os.name == "posix"


def _exists(path: str) -> bool:
    return Path(path).exists()


def _is_dir(path: str) -> bool:
    return Path(path).is_dir()


def in_sandbox() -> bool:
    return os.environ.get("PROBEGUARD_SANDBOX") == "1" and _is_posix() and _exists("/.dockerenv")


def on_kaggle() -> bool:
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ and _is_dir("/kaggle")


def isolated() -> bool:
    return in_sandbox() or on_kaggle()


def require_isolated(what: str = "attack code") -> None:
    if not isolated():
        raise RuntimeError(
            f"{what} runs only inside the hardened sandbox (make sandbox-test) or on Kaggle; "
            "see docs/ethics.md, 'Execution sandbox'"
        )
