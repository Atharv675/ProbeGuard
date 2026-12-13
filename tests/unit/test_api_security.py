"""Phase 8 API hardening: JWT, roles, rate limits, body size, headers, audit log, masking."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from probeguard.api.main import create_app
from probeguard.api.security import (
    AuditLog,
    AuthError,
    RateLimiter,
    UserStore,
    check_password,
    hash_password,
    issue_token,
    verify_token,
)
from probeguard.api.stores import JobsStore, ResultsStore
from probeguard.settings import RuntimeSettings

SECRET = "s" * 40
HASH = "ab" * 32


def _b64(d: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()


# ----------------------------------------------------------------------------- tokens
def test_token_roundtrip_and_claims() -> None:
    tok = issue_token("alice", "admin", SECRET, ttl_s=60, now=1000)
    c = verify_token(tok, SECRET, now=1010)
    assert (c["sub"], c["role"], c["exp"], c["iss"]) == ("alice", "admin", 1060, "probeguard")


@pytest.mark.parametrize("case", ["tampered", "wrong_secret", "expired", "alg_none", "garbage"])
def test_token_rejections(case: str) -> None:
    tok = issue_token("bob", "viewer", SECRET, ttl_s=60, now=1000)
    head, body, sig = tok.split(".")
    now = 1010.0
    if case == "tampered":  # viewer tries to become admin
        claims = json.loads(base64.urlsafe_b64decode(body + "=="))
        tok = f"{head}.{_b64({**claims, 'role': 'admin'})}.{sig}"
    elif case == "wrong_secret":
        tok = issue_token("bob", "viewer", "x" * 40, ttl_s=60, now=1000)
    elif case == "expired":
        now = 1000 + 60 + 31
    elif case == "alg_none":
        tok = f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{body}."
    else:
        tok = "not-a-token"
    with pytest.raises(AuthError):
        verify_token(tok, SECRET, now=now)


def test_short_secret_and_bad_role_refused() -> None:
    with pytest.raises(ValueError, match="at least"):
        issue_token("a", "viewer", "short")
    with pytest.raises(ValueError, match="role"):
        issue_token("a", "root", SECRET)  # type: ignore[arg-type]


def test_password_hashing() -> None:
    h = hash_password("correct horse battery")
    assert h.startswith("scrypt$")
    assert "correct" not in h
    assert check_password("correct horse battery", h)
    assert not check_password("wrong password!!", h)
    assert not check_password("anything at all", "garbage")
    with pytest.raises(ValueError, match="at least 10"):
        hash_password("short")


def test_rate_limiter_sliding_window() -> None:
    t = [0.0]
    rl = RateLimiter(2, window_s=10, clock=lambda: t[0])
    assert rl.hit("k") == 0.0
    assert rl.hit("k") == 0.0
    assert rl.hit("k") > 0
    assert rl.hit("other") == 0.0
    t[0] = 10.5
    assert rl.hit("k") == 0.0


def test_audit_log_refuses_secrets(tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "a" / "audit.jsonl")
    log.write(action="login", user="u")
    with pytest.raises(ValueError, match="must not contain"):
        log.write(action="x", password="p")
    with pytest.raises(ValueError, match="must not contain"):
        log.write(action="x", suffix="abc")
    assert [e["action"] for e in log.tail()] == ["login"]


# ----------------------------------------------------------------------------- app
@pytest.fixture
def setup(tmp_path: Path) -> dict:
    users = tmp_path / "users.json"
    users.write_text(json.dumps({"users": [
        {"name": "admin", "role": "admin", "password_hash": hash_password("admin-password-1")},
        {"name": "viewer", "role": "viewer", "password_hash": hash_password("viewer-password-1")},
    ]}))  # fmt: skip
    res = tmp_path / "results"
    (res / "phase4").mkdir(parents=True)
    (res / "phase4" / "job_summary.json").write_text(json.dumps({
        "verify": {"job_id": "attack-smoke-cpu-x", "status": "done", "sessions": 2},
        "session_report": {"device": "cpu"}, "suffix_hash": HASH, "end_to_end_asr": 0.0,
    }))  # fmt: skip
    return {"users": UserStore(users), "jobs": JobsStore(res), "audit": AuditLog(None),
            "results": ResultsStore(res, tmp_path / "EXP.md")}  # fmt: skip


def client(setup: dict, **kw: object) -> TestClient:
    s = RuntimeSettings(env="test", jwt_secret=SECRET, **kw)  # type: ignore[arg-type]
    app = create_app(s, results=setup["results"], users=setup["users"], audit=setup["audit"],
                     jobs=setup["jobs"])  # fmt: skip
    return TestClient(app)


def login(c: TestClient, user: str) -> str:
    r = c.post("/auth/login", json={"username": user, "password": f"{user}-password-1"})
    assert r.status_code == 200, r.text
    tok: str = r.json()["access_token"]
    return tok


def test_login_roles_and_admin_routes(setup: dict) -> None:
    c = client(setup)
    assert c.post("/auth/login", json={"username": "admin", "password": "nope"}).status_code == 401
    assert c.post("/auth/login", json={"username": "ghost", "password": "x"}).status_code == 401
    a, v = login(c, "admin"), login(c, "viewer")
    assert c.get("/auth/me", headers={"Authorization": f"Bearer {v}"}).json()["role"] == "viewer"
    assert c.get("/admin/audit").status_code == 401
    assert c.get("/admin/audit", headers={"Authorization": f"Bearer {v}"}).status_code == 403
    r = c.get("/admin/audit", headers={"Authorization": f"Bearer {a}"})
    assert r.status_code == 200
    actions = [e["action"] for e in r.json()["entries"]]
    assert actions.count("login_failed") == 2
    assert "login" in actions
    assert "admin_denied" in actions
    text = json.dumps(r.json())
    assert "password-1" not in text
    assert a not in text
    assert c.get("/admin/audit", headers={"Authorization": "Bearer junk"}).status_code == 401
    assert c.get("/admin/audit", headers={"Authorization": f"Basic {a}"}).status_code == 401


def test_jobs_masked_for_viewers_hash_for_admin(setup: dict) -> None:
    c = client(setup)
    anon = c.get("/jobs").json()
    assert anon["suffixes"] == "masked"
    job = anon["jobs"][0]
    assert job["suffix"].startswith("[suffix hidden")
    assert "suffix_hash" not in job
    assert HASH not in json.dumps(anon)
    a = login(c, "admin")
    full = c.get("/jobs/attack-smoke-cpu-x", headers={"Authorization": f"Bearer {a}"}).json()
    assert full["suffix_hash"] == HASH
    assert c.get("/jobs/nope").status_code == 404
    rev = c.get("/admin/jobs/attack-smoke-cpu-x/suffix", headers={"Authorization": f"Bearer {a}"})
    assert rev.json()["available"] is False  # plaintext never on this server
    assert c.get("/admin/jobs/attack-smoke-cpu-x/suffix").status_code == 401


def test_no_route_launches_or_stops_attacks(setup: dict) -> None:
    app = client(setup).app
    for r in app.routes:  # type: ignore[attr-defined]
        path, methods = getattr(r, "path", ""), getattr(r, "methods", set()) or set()
        assert "attack" not in path
        if path.startswith(("/jobs", "/admin")):
            assert methods <= {"GET", "HEAD"}, (path, methods)


def test_read_access_viewer_requires_token(setup: dict) -> None:
    c = client(setup, read_access="viewer")
    assert c.get("/jobs").status_code == 401
    assert c.get("/experiments").status_code == 401
    assert c.get("/health").status_code == 200  # health stays open
    v = login(c, "viewer")
    assert c.get("/jobs", headers={"Authorization": f"Bearer {v}"}).status_code == 200


def test_login_disabled_without_secret(setup: dict) -> None:
    app = create_app(RuntimeSettings(env="test"), results=setup["results"], users=setup["users"],
                     audit=setup["audit"], jobs=setup["jobs"])  # fmt: skip
    c = TestClient(app)
    r = c.post("/auth/login", json={"username": "admin", "password": "admin-password-1"})
    assert r.status_code == 503
    assert c.get("/admin/audit").status_code == 401


def test_rate_limits(setup: dict) -> None:
    c = client(setup, login_rate_limit_per_min=3, rate_limit_per_min=50)
    codes = [c.post("/auth/login", json={"username": "x", "password": "y"}).status_code
             for _ in range(5)]  # fmt: skip
    assert codes == [401, 401, 401, 429, 429]
    c2 = client(setup, rate_limit_per_min=3)
    codes = [c2.get("/health").status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    assert "Retry-After" in c2.get("/health").headers


def test_body_size_limit_and_headers(setup: dict) -> None:
    c = client(setup, max_body_bytes=2048)
    big = {"document": "x" * 5000}
    assert c.post("/detect", json=big).status_code == 413

    def chunks():  # no Content-Length: the middleware must count real bytes
        for _ in range(5):
            yield b"a" * 1000

    r = c.post("/detect", content=chunks(), headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    h = c.get("/health").headers
    assert h["X-Content-Type-Options"] == "nosniff"
    assert h["X-Frame-Options"] == "DENY"
    assert (
        c.post("/auth/login", json={"username": "a", "password": "b"}).headers["Cache-Control"]
        == "no-store"
    )


def test_cors_wildcard_refused() -> None:
    with pytest.raises(ValueError, match="allow-list"):
        create_app(RuntimeSettings(env="test", cors_origins=["*"]))


def test_docs_hidden_in_prod(setup: dict) -> None:
    app = create_app(RuntimeSettings(env="prod"), results=setup["results"], jobs=setup["jobs"])
    assert TestClient(app).get("/docs").status_code == 404
