"""FastAPI app. Phase 3: read-only results / experiments, and the Detector Playground
(``/examples``, ``/detect``, ``/explain``).

Ethics rule 5: no attack endpoint exists; attack routes arrive in Phase 4+ behind an admin-only
router. Auth (JWT, roles), rate limits and the audit log arrive in Phase 8; request bodies are
already size-limited here.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from probeguard import __version__
from probeguard.api.live import LiveClassifiers
from probeguard.api.stores import ExampleStore, ResultsStore, load_example_store
from probeguard.settings import REPO_ROOT, RuntimeSettings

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


def create_app(
    settings: RuntimeSettings | None = None,
    results: ResultsStore | None = None,
    examples: ExampleStore | None = None,
    live: LiveClassifiers | None = None,
) -> FastAPI:
    settings = settings or RuntimeSettings()
    app = FastAPI(title="ProbeGuard API", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,  # explicit allow-list, never "*"
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )
    res = results or ResultsStore(REPO_ROOT / "results", REPO_ROOT / "docs" / "EXPERIMENTS.md")
    live_clf = live or LiveClassifiers(settings.hf_home)
    state: dict[str, Any] = {"examples": examples}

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

    @app.get("/results")
    def results_index() -> list[dict[str, Any]]:
        return res.available()

    @app.get("/results/{name}")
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

    @app.get("/experiments")
    def experiments() -> list[dict[str, Any]]:
        return res.experiments()

    @app.get("/examples")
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

    @app.get("/examples/{example_id}")
    def example(example_id: str) -> dict[str, Any]:
        try:
            return ex_store().get(example_id)
        except KeyError:
            raise HTTPException(404, "unknown example id") from None

    @app.post("/detect")
    def detect(req: DetectRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        if req.example_id is not None:
            try:
                comps = ex_store().detect(req.example_id)
            except KeyError:
                raise HTTPException(404, "unknown example id") from None
            mode = "example"
        else:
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

    @app.get("/roc/{detector}")
    def roc(detector: str, slice: str = "tt_official") -> dict[str, Any]:
        try:
            return ex_store().roc(detector, slice)
        except KeyError:
            raise HTTPException(404, "unknown detector or slice") from None
        except FileNotFoundError:
            raise HTTPException(404, "scores not available for this detector") from None

    @app.post("/explain")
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

    return app


app = create_app()
