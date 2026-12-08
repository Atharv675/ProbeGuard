"""FastAPI app. Phase 0: only ``/health``. Auth, /detect, /jobs etc. arrive in later phases.

Ethics rule 5: attack endpoints will live under an admin-only router; none exist yet.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from probeguard import __version__
from probeguard.settings import RuntimeSettings


def create_app(settings: RuntimeSettings | None = None) -> FastAPI:
    settings = settings or RuntimeSettings()
    app = FastAPI(title="ProbeGuard API", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,  # explicit allow-list, never "*"
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__, "env": settings.env}

    return app


app = create_app()
