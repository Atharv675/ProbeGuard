"""API security (Phase 8, BRIEF section 8 / ethics rule 5), standard library only.

* **JWT (HS256)**: :func:`issue_token` / :func:`verify_token`. Only HS256 is accepted (``alg``
  must match exactly, so ``none`` and algorithm confusion are rejected). Every token carries
  ``sub``, ``role`` (admin | viewer), ``iat``, ``exp``, ``iss``. The secret comes from
  ``PROBEGUARD_JWT_SECRET`` (environment or the human-owned ``.env``); tooling never reads or
  prints it. With no secret, login is disabled (503) and admin routes are closed.
* **Passwords**: scrypt with a random salt (:func:`hash_password` / :func:`check_password`).
  The users file (``PROBEGUARD_USERS_FILE``, JSON, git-ignored) holds only hashes. Add a user
  with ``python -m probeguard.api.security add-user <name> <role> <users.json>`` (asks for the
  password, never echoes it).
* **Rate limits**: :class:`RateLimiter`, a sliding window per client key, kept in memory. That
  is enough for one API process; several workers would need Redis (noted in DECISIONS).
* **Request size**: :class:`BodySizeLimit` (ASGI) counts the real body bytes, including chunked
  uploads without Content-Length, and answers 413.
* **Audit log**: :class:`AuditLog`, append-only JSON lines (who, role, action, path, status,
  client). Never logs passwords, tokens or suffixes.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sys
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Role = Literal["admin", "viewer"]
ROLES: tuple[Role, ...] = ("admin", "viewer")
ISSUER = "probeguard"
_HEADER = {"alg": "HS256", "typ": "JWT"}
MIN_SECRET_BYTES = 32


class AuthError(Exception):
    """Invalid, expired or forged token (the message is safe to show)."""


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _check_secret(secret: str) -> bytes:
    key = secret.encode("utf-8")
    if len(key) < MIN_SECRET_BYTES:
        raise ValueError(f"JWT secret must be at least {MIN_SECRET_BYTES} bytes")
    return key


def issue_token(
    sub: str, role: Role, secret: str, ttl_s: int = 3600, now: float | None = None
) -> str:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}")
    iat = int(time.time() if now is None else now)
    claims = {"sub": sub, "role": role, "iat": iat, "exp": iat + int(ttl_s), "iss": ISSUER}
    head = _b64(json.dumps(_HEADER, separators=(",", ":")).encode())
    body = _b64(json.dumps(claims, separators=(",", ":")).encode())
    sig = hmac.new(_check_secret(secret), f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{_b64(sig)}"


def verify_token(
    token: str, secret: str, now: float | None = None, leeway_s: int = 30
) -> dict[str, Any]:
    try:
        head_s, body_s, sig_s = token.split(".")
        header = json.loads(_unb64(head_s))
        claims = json.loads(_unb64(body_s))
        sig = _unb64(sig_s)
    except (ValueError, json.JSONDecodeError):
        raise AuthError("malformed token") from None
    if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("typ") != "JWT":
        raise AuthError("unsupported token algorithm")
    want = hmac.new(_check_secret(secret), f"{head_s}.{body_s}".encode(), hashlib.sha256).digest()
    if not hmac.compare_digest(sig, want):
        raise AuthError("bad signature")
    if not isinstance(claims, dict):
        raise AuthError("malformed token")
    t = time.time() if now is None else now
    if claims.get("iss") != ISSUER or claims.get("role") not in ROLES or not claims.get("sub"):
        raise AuthError("invalid claims")
    exp = claims.get("exp")
    if not isinstance(exp, int) or t > exp + leeway_s:
        raise AuthError("token expired")
    return claims


# --------------------------------------------------------------------------------- passwords
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


def hash_password(password: str, salt: bytes | None = None) -> str:
    if len(password) < 10:
        raise ValueError("password must be at least 10 characters")
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **_SCRYPT)
    return f"scrypt${_SCRYPT['n']}${_SCRYPT['r']}${_SCRYPT['p']}${_b64(salt)}${_b64(dk)}"


def check_password(password: str, stored: str) -> bool:
    try:
        algo, n, r, p, salt_s, dk_s = stored.split("$")
        if algo != "scrypt":
            return False
        dk = hashlib.scrypt(
            password.encode(), salt=_unb64(salt_s), dklen=32, n=int(n), r=int(r), p=int(p)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(dk, _unb64(dk_s))


@dataclass(frozen=True)
class User:
    name: str
    role: Role
    password_hash: str


# A fixed dummy hash so unknown users cost the same scrypt time as known ones (no user probing).
_DUMMY_HASH = hash_password("dummy-password-never-valid", salt=b"\0" * 16)


class UserStore:
    """Users from a JSON file: {"users": [{"name", "role", "password_hash"}]}; missing = none."""

    def __init__(self, path: Path | None) -> None:
        self.users: dict[str, User] = {}
        if path is not None and Path(path).exists():
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            for u in raw.get("users", []):
                if u.get("role") not in ROLES:
                    raise ValueError(f"user {u.get('name')!r}: unknown role")
                self.users[u["name"]] = User(u["name"], u["role"], u["password_hash"])

    def authenticate(self, name: str, password: str) -> User | None:
        user = self.users.get(name)
        ok = check_password(password, user.password_hash if user else _DUMMY_HASH)
        return user if (user and ok) else None


# --------------------------------------------------------------------------------- rate limits
class RateLimiter:
    """At most ``limit`` hits per ``window_s`` seconds per key (sliding window, thread-safe)."""

    def __init__(
        self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit, self.window, self.clock = limit, window_s, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> float:
        """Record a hit. Returns 0.0 if allowed, else the seconds until the next allowed hit."""
        now = self.clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return max(0.001, self.window - (now - q[0]))
            q.append(now)
            if len(self._hits) > 10_000:  # bound memory: drop idle keys
                for k in [k for k, v in self._hits.items() if not v][:5_000]:
                    del self._hits[k]
            return 0.0


# --------------------------------------------------------------------------------- body size
Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


class BodySizeLimit:
    """ASGI middleware: reject request bodies over ``max_bytes`` with 413 (counts real bytes).

    The body is read here first (it is small: at most ``max_bytes``), then replayed to the app,
    so a chunked upload without Content-Length is also caught before any route parses it.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        for k, v in scope.get("headers", []):
            if k == b"content-length" and v.isdigit() and int(v) > self.max_bytes:
                await _send_413(send, self.max_bytes)
                return
        chunks: list[bytes] = []
        seen = 0
        while True:
            msg = await receive()
            if msg["type"] != "http.request":  # client disconnected
                await self.app(scope, _replay([], msg), send)
                return
            body = msg.get("body", b"")
            seen += len(body)
            if seen > self.max_bytes:
                await _send_413(send, self.max_bytes)
                return
            chunks.append(body)
            if not msg.get("more_body", False):
                break
        await self.app(scope, _replay(chunks, None), send)


def _replay(chunks: list[bytes], final: Message | None) -> Receive:
    sent = False

    async def receive() -> Message:
        nonlocal sent
        if not sent:
            sent = True
            if final is not None:
                return final
            return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
        return {"type": "http.disconnect"}

    return receive


async def _send_413(send: Send, max_bytes: int) -> None:
    body = json.dumps({"detail": f"request body over {max_bytes} bytes"}).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


# --------------------------------------------------------------------------------- audit log
_FORBIDDEN_AUDIT_KEYS = {"password", "token", "access_token", "suffix", "suffix_text", "secret"}


class AuditLog:
    """Append-only JSON lines. ``path=None`` keeps entries in memory only (tests, dev)."""

    def __init__(self, path: Path | None) -> None:
        self.path = Path(path) if path else None
        self._mem: deque[dict[str, Any]] = deque(maxlen=1000)
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, **entry: Any) -> None:
        bad = _FORBIDDEN_AUDIT_KEYS & set(entry)
        if bad:
            raise ValueError(f"audit entries must not contain {sorted(bad)}")
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry}
        with self._lock:
            self._mem.append(rec)
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")

    def tail(self, n: int = 100) -> list[dict[str, Any]]:
        if self.path and self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines()[-n:]
            return [json.loads(x) for x in lines if x.strip()]
        return list(self._mem)[-n:]


# --------------------------------------------------------------------------------- CLI
def _add_user(argv: list[str]) -> int:
    import getpass

    if len(argv) != 3 or argv[1] not in ROLES:
        print(
            "usage: python -m probeguard.api.security add-user <name> <admin|viewer> <users.json>"
        )
        return 2
    name, role, path = argv[0], argv[1], Path(argv[2])
    pw = getpass.getpass(f"password for {name}: ")
    if pw != getpass.getpass("repeat: "):
        print("passwords differ")
        return 1
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"users": []}
    data["users"] = [u for u in data["users"] if u["name"] != name]
    data["users"].append({"name": name, "role": role, "password_hash": hash_password(pw)})
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"saved {name} ({role}) to {path} (hash only)")
    return 0


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["add-user"]:
        sys.exit(_add_user(args[1:]))
    print(__doc__)
    sys.exit(2)
