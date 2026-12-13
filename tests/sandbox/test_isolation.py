"""Proves the sandbox container is really hardened. Runs only via `make sandbox-test`."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

pytestmark = pytest.mark.sandbox


def _status(field: str) -> str:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return line.split(":", 1)[1].strip()
    raise KeyError(field)


def _fails(fn: object, *args: object) -> bool:
    try:
        fn(*args)  # type: ignore[operator]
    except OSError:
        return True
    return False


def test_no_network() -> None:
    assert _fails(socket.create_connection, ("1.1.1.1", 53), 3)
    assert _fails(socket.getaddrinfo, "example.com", 443)
    ifaces = {name for _, name in socket.if_nameindex()}
    assert ifaces <= {"lo"}, ifaces


def test_not_root_no_caps_no_new_privs() -> None:
    assert os.getuid() != 0
    assert os.geteuid() != 0
    assert int(_status("CapEff"), 16) == 0
    assert int(_status("CapPrm"), 16) == 0
    assert _status("NoNewPrivs") == "1"


def test_filesystems_read_only() -> None:
    for target in ("/usr/probe_write_test", "/work/probe_write_test", "/work/probeguard/x.py"):
        assert _fails(Path(target).write_text, "x"), target
    Path("/tmp/ok").write_text("tmp is the only writable place")


def test_no_secrets_or_data_mounted() -> None:
    for p in ("/work/.env", "/work/local.env", "/work/.git", "/work/secrets", "/work/artifacts"):
        assert not Path(p).exists(), p
    assert not any(k for k in os.environ if "TOKEN" in k or "SECRET" in k or k.startswith("HF_"))


def test_resource_limits() -> None:
    mem = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    pids = Path("/sys/fs/cgroup/pids.max").read_text().strip()
    assert mem != "max"
    assert int(mem) <= 8 * 2**30
    assert pids != "max"


def test_attack_guard_allows_sandbox() -> None:
    import probeguard.attacks as attacks  # raises outside the sandbox

    assert attacks.require_isolated is not None
