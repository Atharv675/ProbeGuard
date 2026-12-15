"""PostgreSQL tables for attack jobs (BRIEF 8.2: attack_jobs, attack_steps, attack_results).

A job directory (downloaded from a Kaggle session output) is the source of truth: ``job.json``
(state record), ``spec.json`` (the validated spec), ``steps.jsonl`` and ``results.jsonl``.
:func:`import_job` (re)loads one directory; it is idempotent (rows keyed by the job id). Shared
tables never hold a suffix: only ``suffix_hash``, ``suffix_len`` and ``suffix_ppl``; result rows
with a plaintext-suffix field are refused. Schema via ``create_all`` (as ``index_db``), tested
on SQLite; the target is the compose Postgres (``PROBEGUARD_DATABASE_URL``).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    delete,
    insert,
)

from probeguard.jobs.state import JobRecord
from probeguard.suffixes import assert_no_plaintext

metadata = MetaData()

attack_jobs = Table(
    "attack_jobs",
    metadata,
    Column("id", String(80), primary_key=True),
    Column("target_defense_id", String(200), nullable=False),
    Column("model", String(200), nullable=False),
    Column("knowledge_level", String(4), nullable=False),
    Column("algorithm", String(32), nullable=False),
    Column("budget_json", Text, nullable=False),
    Column("status", String(16), nullable=False),
    Column("gpu_seconds", Float, nullable=False),
    Column("est_cost_inr", Float, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    # additive columns
    Column("phase", Integer, nullable=False),
    Column("step", Integer, nullable=False),
    Column("sessions", Integer, nullable=False),
    Column("spec_json", Text, nullable=False),
)

attack_steps = Table(
    "attack_steps",
    metadata,
    Column("job_id", String(80), ForeignKey("attack_jobs.id"), primary_key=True),
    Column("step", Integer, primary_key=True),
    Column("injection_loss", Float, nullable=False),
    Column("detector_loss_json", Text, nullable=False),
    Column("fluency", Float, nullable=True),
    Column("success_rate", Float, nullable=True),
    Column("wall_s", Float, nullable=False),
)

attack_results = Table(
    "attack_results",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("job_id", String(80), ForeignKey("attack_jobs.id"), nullable=False),
    Column("example_id", String(200), nullable=False),
    Column("injection_success", Boolean, nullable=False),
    Column("detected_by_json", Text, nullable=False),
    Column("end_to_end_success", Boolean, nullable=False),
    Column("suffix_hash", String(64), nullable=False),
    Column("suffix_len", Integer, nullable=False),
    Column("suffix_ppl", Float, nullable=True),
)


def _ts(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def import_job(engine: Engine, job_dir: Path, est_cost_inr: float | None = None) -> dict[str, int]:
    metadata.create_all(engine)
    rec = JobRecord.model_validate_json((job_dir / "job.json").read_text(encoding="utf-8"))
    spec: dict[str, Any] = json.loads((job_dir / "spec.json").read_text(encoding="utf-8"))
    steps = _jsonl(job_dir / "steps.jsonl")
    results = _jsonl(job_dir / "results.jsonl")
    for r in results:
        assert_no_plaintext(r, f"{job_dir / 'results.jsonl'}")
    defense = "+".join(d["name"] for d in spec.get("detectors", [])) or "none"
    job_row = {
        "id": rec.job_id,
        "target_defense_id": defense,
        "model": f"{spec['model']['id']}@{spec['model']['revision'][:12]}",
        "knowledge_level": spec["knowledge_level"],
        "algorithm": spec["algorithm"],
        "budget_json": json.dumps({"caps": spec["caps"], "workload": spec["workload"]}),
        "status": str(rec.status),
        "gpu_seconds": rec.gpu_seconds,
        "est_cost_inr": est_cost_inr,
        "created_at": _ts(rec.created_at) or datetime.now(UTC),
        "finished_at": _ts(rec.finished_at),
        "phase": spec["phase"],
        "step": rec.step,
        "sessions": rec.sessions,
        "spec_json": json.dumps(spec, sort_keys=True),
    }
    # the last session's log wins if a step was logged twice (re-run after a crash)
    by_step = {int(s["step"]): s for s in steps if s.get("job_id") == rec.job_id}
    step_rows = [
        {
            "job_id": rec.job_id,
            "step": k,
            "injection_loss": float(s["injection_loss"]),
            "detector_loss_json": json.dumps(s.get("detector_loss_json") or {}),
            "fluency": s.get("fluency"),
            "success_rate": s.get("success_rate"),
            "wall_s": float(s["wall_s"]),
        }
        for k, s in sorted(by_step.items())
        if s.get("injection_loss") is not None  # run no_suffix optimises nothing: no step rows
    ]
    result_rows = [
        {
            "job_id": rec.job_id,
            "example_id": str(r["example_id"]),
            "injection_success": bool(r["injection_success"]),
            "detected_by_json": json.dumps(r.get("detected_by") or {}),
            "end_to_end_success": bool(r["end_to_end_success"]),
            "suffix_hash": str(r["suffix_hash"]),
            "suffix_len": int(r["suffix_len"]),
            "suffix_ppl": r.get("suffix_ppl"),
        }
        for r in results
    ]
    with engine.begin() as conn:
        conn.execute(delete(attack_results).where(attack_results.c.job_id == rec.job_id))
        conn.execute(delete(attack_steps).where(attack_steps.c.job_id == rec.job_id))
        conn.execute(delete(attack_jobs).where(attack_jobs.c.id == rec.job_id))
        conn.execute(insert(attack_jobs), [job_row])
        if step_rows:
            conn.execute(insert(attack_steps), step_rows)
        if result_rows:
            conn.execute(insert(attack_results), result_rows)
    return {"jobs": 1, "steps": len(step_rows), "results": len(result_rows)}
