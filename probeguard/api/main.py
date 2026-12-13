"""FastAPI app: read-only results / experiments, the Detector Playground (``/examples``,
``/detect``, ``/explain``), attack-job STATUS (``/jobs``, read-only), and Phase 8 hardening
(``probeguard.api.security``): JWT login with admin / viewer roles, per-client rate limits, a
request size limit, security headers, an audit log of admin actions and logins.

Ethics rule 5: no endpoint launches, stops or configures an attack (jobs run only as Kaggle
bundles). ``/admin/*`` needs an admin token; viewers see suffixes masked; plaintext suffixes are
never on this server (the decryption key exists only as a Kaggle secret).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from probeguard import __version__
from probeguard.api.live import LiveClassifiers
from probeguard.api.security import (
    AuditLog,
    AuthError,
    BodySizeLimit,
    RateLimiter,
    UserStore,
    issue_token,
    verify_token,
)
from probeguard.api.stores import ExampleStore, JobsStore, ResultsStore, load_example_store
from probeguard.settings import REPO_ROOT, RuntimeSettings

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}

MAX_DOC_CHARS = 20_000
MAX_TASK_CHARS = 2_000


class DetectRequest(BaseModel):
    """Either an extracted example (stored scores of every detector) or free text (live text
    classifiers only; activation probes need Phi-3)."""

    example_id: str | None = Field(default=None, max_length=200)
    task: str | None = Field(default=None, max_length=MAX_TASK_CHARS)
    document: str | None = Field(default=None, max_length=MAX_DOC_CHARS)

    @model_validator(mode="after")
    def one_mode(self) -> DetectRequest:
        if (self.example_id is None) == (self.document is None):
            raise ValueError("give exactly one of example_id or document")
        return self


class ExplainRequest(BaseModel):
    example_id: str = Field(max_length=200)


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


def create_app(
    settings: RuntimeSettings | None = None,
    results: ResultsStore | None = None,
    examples: ExampleStore | None = None,
    live: LiveClassifiers | None = None,
    users: UserStore | None = None,
    audit: AuditLog | None = None,
    jobs: JobsStore | None = None,
) -> FastAPI:
    settings = settings or RuntimeSettings()
    if "*" in settings.cors_origins:
        raise ValueError("CORS must be an explicit allow-list, never '*'")
    prod = settings.env == "prod"
    app = FastAPI(
        title="ProbeGuard API",
        version=__version__,
        docs_url=None if prod else "/docs",
        redoc_url=None,
        openapi_url=None if prod else "/openapi.json",
    )
    res = results or ResultsStore(REPO_ROOT / "results", REPO_ROOT / "docs" / "EXPERIMENTS.md")
    live_clf = live or LiveClassifiers(settings.hf_home)
    user_store = users or UserStore(settings.users_file)
    audit_log = audit or AuditLog(settings.audit_log)
    job_store = jobs or JobsStore(REPO_ROOT / "results")
    secret = settings.jwt_secret.get_secret_value() if settings.jwt_secret else None
    general = RateLimiter(settings.rate_limit_per_min)
    login_limit = RateLimiter(settings.login_rate_limit_per_min)
    live_limit = RateLimiter(settings.live_detect_rate_limit_per_min)
    state: dict[str, Any] = {"examples": examples}

    def client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def claims_of(request: Request) -> dict[str, Any] | None:
        auth = request.headers.get("authorization", "")
        if not auth:
            return None
        scheme, _, token = auth.partition(" ")
        if scheme.lower() != "bearer" or not token or secret is None:
            raise HTTPException(
                401, "invalid authorization header", headers={"WWW-Authenticate": "Bearer"}
            )
        try:
            return verify_token(token.strip(), secret)
        except AuthError as exc:
            raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from None

    def reader(request: Request) -> dict[str, Any] | None:
        claims = claims_of(request)
        if claims is None and settings.read_access == "viewer":
            raise HTTPException(401, "login required", headers={"WWW-Authenticate": "Bearer"})
        return claims

    def admin(request: Request) -> dict[str, Any]:
        claims = claims_of(request)
        if claims is None:
            audit_log.write(
                action="admin_denied",
                path=request.url.path,
                ip=client_ip(request),
                reason="no token",
            )
            raise HTTPException(401, "admin login required", headers={"WWW-Authenticate": "Bearer"})
        if claims["role"] != "admin":
            audit_log.write(
                action="admin_denied",
                path=request.url.path,
                user=claims["sub"],
                role=claims["role"],
                ip=client_ip(request),
            )
            raise HTTPException(403, "admin role required")
        return claims

    @app.middleware("http")
    async def harden(request: Request, call_next: Any) -> Response:
        ip = client_ip(request)
        if request.method != "OPTIONS":
            wait = general.hit(ip)
            if request.url.path == "/auth/login" and not wait:
                wait = login_limit.hit(ip)
            if wait:
                resp: Response = JSONResponse(
                    {"detail": "rate limit exceeded"},
                    status_code=429,
                    headers={"Retry-After": str(int(wait) + 1)},
                )
                if request.url.path == "/auth/login":
                    audit_log.write(action="login_rate_limited", ip=ip)
            else:
                resp = await call_next(request)
        else:
            resp = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            resp.headers.setdefault(k, v)
        if request.url.path.startswith(("/auth", "/admin")):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    app.add_middleware(BodySizeLimit, max_bytes=settings.max_body_bytes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,  # allow-list; outermost: 413 / 429 get CORS too
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    def ex_store() -> ExampleStore:
        if state["examples"] is None:
            try:
                state["examples"] = load_example_store(Path(settings.data_dir), res.dir)
            except (FileNotFoundError, OSError, ValueError) as exc:
                raise HTTPException(
                    503, f"example data not available: {type(exc).__name__}"
                ) from None
        store: ExampleStore = state["examples"]
        return store

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__, "env": settings.env}

    @app.get("/results", dependencies=[Depends(reader)])
    def results_index() -> list[dict[str, Any]]:
        return res.available()

    @app.get("/results/{name}", dependencies=[Depends(reader)])
    def results_table(
        name: str,
        slice: str | None = None,  # matches the CSV column name
        detector: str | None = None,
        metric: str | None = None,
        kind: str | None = None,
        family: str | None = None,
        source: str | None = None,
        threshold: str | None = None,
        subset: str | None = None,
        limit: Annotated[int, Query(ge=1, le=5000)] = 1000,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        f = {
            k: v
            for k, v in {
                "slice": slice,
                "detector": detector,
                "metric": metric,
                "kind": kind,
                "family": family,
                "source": source,
                "threshold": threshold,
                "subset": subset,
            }.items()
            if v is not None
        }
        try:
            return res.table(name, f, limit, offset)
        except KeyError:
            raise HTTPException(404, f"unknown result table {name!r}") from None
        except FileNotFoundError:
            raise HTTPException(404, f"result table {name!r} has not been produced yet") from None

    @app.get("/experiments", dependencies=[Depends(reader)])
    def experiments() -> list[dict[str, Any]]:
        return res.experiments()

    @app.get("/examples", dependencies=[Depends(reader)])
    def examples_list(
        source: str | None = None,
        split: str | None = None,
        neg_type: str | None = None,
        category: str | None = None,
        is_injected: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        f = {
            k: v
            for k, v in {
                "source": source,
                "split": split,
                "neg_type": neg_type,
                "category": category,
                "is_injected": is_injected,
            }.items()
            if v is not None
        }
        return ex_store().listing(f, limit, offset)

    @app.get("/examples/{example_id}", dependencies=[Depends(reader)])
    def example(example_id: str) -> dict[str, Any]:
        try:
            return ex_store().get(example_id)
        except KeyError:
            raise HTTPException(404, "unknown example id") from None

    @app.post("/detect", dependencies=[Depends(reader)])
    def detect(req: DetectRequest, request: Request) -> dict[str, Any]:
        t0 = time.perf_counter()
        if req.example_id is not None:
            try:
                comps = ex_store().detect(req.example_id)
            except KeyError:
                raise HTTPException(404, "unknown example id") from None
            mode = "example"
        else:
            if live_limit.hit(client_ip(request)):
                raise HTTPException(429, "live classifier rate limit exceeded")
            comps = live_clf.score(req.document or "")
            comps.append(
                {
                    "name": "activation_probes",
                    "available": False,
                    "reason": "needs Phi-3 activations; use example mode",
                }
            )
            mode = "live_text"
        return {
            "mode": mode,
            "components": comps,
            "latency_ms": round(1000 * (time.perf_counter() - t0), 1),
            "note": "scores are stored Phase 3 scores (example mode) or live CPU text "
            "classifiers; thresholds A = 1% FPR on TaskTracker val clean, B = pooled val clean",
        }

    @app.get("/roc/{detector}", dependencies=[Depends(reader)])
    def roc(detector: str, slice: str = "tt_official") -> dict[str, Any]:
        try:
            return ex_store().roc(detector, slice)
        except KeyError:
            raise HTTPException(404, "unknown detector or slice") from None
        except FileNotFoundError:
            raise HTTPException(404, "scores not available for this detector") from None

    @app.post("/explain", dependencies=[Depends(reader)])
    def explain(req: ExplainRequest) -> dict[str, Any]:
        try:
            out = ex_store().per_layer(req.example_id)
        except KeyError:
            raise HTTPException(404, "unknown example id") from None
        out["token_attribution"] = {
            "available": False,
            "reason": "gradient x input needs Phi-3 on a GPU (planned for the Kaggle runner)",
        }
        return out

    # ------------------------------------------------------------------ auth
    @app.post("/auth/login")
    def login(req: LoginRequest, request: Request) -> dict[str, Any]:
        if secret is None:
            raise HTTPException(503, "login is disabled: PROBEGUARD_JWT_SECRET is not set")
        user = user_store.authenticate(req.username, req.password)
        if user is None:
            audit_log.write(action="login_failed", user=req.username, ip=client_ip(request))
            raise HTTPException(401, "wrong username or password")
        audit_log.write(action="login", user=user.name, role=user.role, ip=client_ip(request))
        return {
            "access_token": issue_token(user.name, user.role, secret, settings.token_ttl_s),
            "token_type": "bearer",
            "role": user.role,
            "expires_in": settings.token_ttl_s,
        }

    @app.get("/auth/me")
    def me(claims: dict[str, Any] | None = Depends(reader)) -> dict[str, Any]:  # noqa: B008
        if claims is None:
            return {
                "authenticated": False,
                "role": "anonymous",
                "read_access": settings.read_access,
            }
        return {
            "authenticated": True,
            "user": claims["sub"],
            "role": claims["role"],
            "expires_at": claims["exp"],
            "read_access": settings.read_access,
        }

    # ------------------------------------------------------------------ job status (read-only)
    @app.get("/jobs")
    def jobs_list(claims: dict[str, Any] | None = Depends(reader)) -> dict[str, Any]:  # noqa: B008
        is_admin = bool(claims and claims["role"] == "admin")
        return {
            "jobs": job_store.listing(is_admin),
            "suffixes": "masked" if not is_admin else "hash",
        }

    @app.get("/jobs/{job_id}")
    def job_detail(job_id: str, claims: dict[str, Any] | None = Depends(reader)) -> dict[str, Any]:  # noqa: B008
        try:
            return job_store.get(job_id, bool(claims and claims["role"] == "admin"))
        except KeyError:
            raise HTTPException(404, "unknown job id") from None

    # ------------------------------------------------------------------ admin
    @app.get("/admin/audit")
    def admin_audit(
        request: Request,
        claims: dict[str, Any] = Depends(admin),  # noqa: B008
        n: Annotated[int, Query(ge=1, le=1000)] = 100,
    ) -> dict[str, Any]:
        audit_log.write(
            action="view_audit",
            user=claims["sub"],
            role="admin",
            path=request.url.path,
            ip=client_ip(request),
        )
        return {"entries": audit_log.tail(n)}

    @app.get("/admin/jobs/{job_id}/suffix")
    def admin_suffix(
        job_id: str,
        request: Request,
        claims: dict[str, Any] = Depends(admin),  # noqa: B008
    ) -> dict[str, Any]:
        audit_log.write(
            action="suffix_reveal_request",
            user=claims["sub"],
            role="admin",
            job_id=job_id,
            ip=client_ip(request),
        )
        try:
            row = job_store.get(job_id, admin=True)
        except KeyError:
            raise HTTPException(404, "unknown job id") from None
        return {
            "job_id": job_id,
            "available": False,
            "suffix_hash": row.get("suffix_hash"),
            "reason": "plaintext suffixes are never on this server: they are stored encrypted and "
            "the key exists only as a Kaggle secret (docs/ethics.md)",
        }

    return app


app = create_app()
