from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from probeguard import __version__, cli
from probeguard.api.main import create_app
from probeguard.settings import RuntimeSettings


def test_health_ok() -> None:
    client = TestClient(create_app(RuntimeSettings(env="test")))
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": __version__, "env": "test"}


def test_no_attack_routes_exposed_yet() -> None:
    paths = {getattr(r, "path", "") for r in create_app().routes}
    assert not any("attack" in p for p in paths)


def test_cors_is_allow_list_not_wildcard() -> None:
    assert "*" not in RuntimeSettings().cors_origins


def test_cli_budget_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["budget"]) == 0
    assert "TOTAL" in capsys.readouterr().out


def test_cli_cost_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["cost", "--config", "configs/examples/smoke_cost.yaml"]) == 0
    assert "Est. GPU-seconds" in capsys.readouterr().out


def test_cli_future_target_exits_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["future", "attack"]) == 2
    assert "Phase 5" in capsys.readouterr().out
