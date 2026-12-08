"""Checks the docker compose stack is healthy. Run with: make integration (after make up)."""

from __future__ import annotations

import os
import urllib.request

import pytest

pytestmark = pytest.mark.integration

ENDPOINTS = {
    "api": os.environ.get("PG_API_URL", "http://localhost:8000/health"),
    "mlflow": os.environ.get("PG_MLFLOW_URL", "http://localhost:15050/health"),
    "dashboard": os.environ.get("PG_DASHBOARD_URL", "http://localhost:8090/"),
}


@pytest.mark.parametrize("name", sorted(ENDPOINTS))
def test_service_responds(name: str) -> None:
    with urllib.request.urlopen(ENDPOINTS[name], timeout=5) as r:  # localhost only
        assert r.status == 200
