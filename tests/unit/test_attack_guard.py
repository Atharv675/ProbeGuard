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
    monkeypatch.setattr(_guard, "_is_posix", lambda: False)
    monkeypatch.setattr(_guard, "_exists", lambda path: False)
    monkeypatch.setattr(_guard, "_is_dir", lambda path: False)
    assert not _guard.isolated()


def test_sandbox_needs_linux_and_dockerenv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROBEGUARD_SANDBOX", "1")
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(_guard, "_exists", lambda path: path == "/.dockerenv")
    monkeypatch.setattr(_guard, "_is_posix", lambda: True)
    assert _guard.in_sandbox()
    monkeypatch.setattr(_guard, "_is_posix", lambda: False)
    assert not _guard.in_sandbox()


def test_colab_needs_the_colab_package_content_dir_and_linux(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROBEGUARD_SANDBOX", raising=False)
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    monkeypatch.setattr(_guard, "_is_posix", lambda: True)
    monkeypatch.setattr(_guard, "_is_dir", lambda path: path == "/content")
    monkeypatch.setattr(_guard, "_has_module", lambda name: name == "google.colab")
    assert _guard.on_colab()
    assert _guard.isolated()
    monkeypatch.setattr(_guard, "_has_module", lambda name: False)  # /content alone: no
    assert not _guard.on_colab()
    monkeypatch.setattr(_guard, "_has_module", lambda name: name == "google.colab")
    monkeypatch.setattr(_guard, "_is_dir", lambda path: False)  # package alone: no
    assert not _guard.on_colab()
    monkeypatch.setattr(_guard, "_is_dir", lambda path: path == "/content")
    monkeypatch.setattr(_guard, "_is_posix", lambda: False)  # not Linux: no
    assert not _guard.on_colab()


def test_has_module_survives_a_missing_parent_package() -> None:
    assert not _guard._has_module("no_such_pkg_pg.colab")
    assert _guard._has_module("json")
