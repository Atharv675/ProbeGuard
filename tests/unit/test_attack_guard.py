"""On the host (and in CI) the attack package refuses to import."""

from __future__ import annotations

import importlib
import sys

import pytest

from probeguard import isolation as _guard


def test_attack_package_refuses_outside_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROBEGUARD_SANDBOX", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    sys.modules.pop("probeguard.attacks", None)
    assert not _guard.isolated()
    with pytest.raises(RuntimeError, match="sandbox"):
        importlib.import_module("probeguard.attacks")


def test_env_var_alone_is_not_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROBEGUARD_SANDBOX", "1")
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    monkeypatch.setattr(_guard.os, "name", "nt")
    monkeypatch.setattr(_guard.Path, "exists", lambda self: False)
    monkeypatch.setattr(_guard.Path, "is_dir", lambda self: False)
    assert not _guard.isolated()
