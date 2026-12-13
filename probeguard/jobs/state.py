"""Job state machine, persisted as ``job.json`` in the job directory (atomic writes).

    queued -> running -> done
                      -> stopped  (stop file / session step limit)  -> running (resume)
                      -> capped   (wall or GPU-seconds cap)          -> running (cap raised)
                      -> failed   (exception; last checkpoint kept)  -> running (resume)

A checkpoint is an event inside ``running`` (``record.last_checkpoint_step``), not a status.
``done`` is final. Every transition is appended to ``history`` with a timestamp and reason.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    STOPPED = "stopped"
    CAPPED = "capped"
    FAILED = "failed"


ALLOWED: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.RUNNING, JobStatus.STOPPED}),
    JobStatus.RUNNING: frozenset(
        {JobStatus.DONE, JobStatus.STOPPED, JobStatus.CAPPED, JobStatus.FAILED}
    ),
    JobStatus.STOPPED: frozenset({JobStatus.RUNNING}),
    JobStatus.CAPPED: frozenset({JobStatus.RUNNING}),
    JobStatus.FAILED: frozenset({JobStatus.RUNNING}),
    JobStatus.DONE: frozenset(),
}


class IllegalTransitionError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobRecord(BaseModel):
    job_id: str
    status: JobStatus = JobStatus.QUEUED
    step: int = 0  # last completed step
    last_checkpoint_step: int | None = None
    gpu_seconds: float = 0.0
    wall_seconds: float = 0.0
    sessions: int = 0
    created_at: str = ""
    updated_at: str = ""
    finished_at: str | None = None
    reason: str = ""
    history: list[dict[str, Any]] = []

    def transition(self, new: JobStatus, reason: str = "") -> None:
        if new not in ALLOWED[self.status]:
            raise IllegalTransitionError(f"{self.status} -> {new} is not allowed ({self.job_id})")
        ts = now()
        self.history.append({"at": ts, "from": self.status, "to": new, "reason": reason})
        self.status = new
        self.reason = reason
        self.updated_at = ts
        if new is JobStatus.DONE:
            self.finished_at = ts


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def load_record(job_dir: Path, job_id: str) -> JobRecord:
    p = job_dir / "job.json"
    if p.exists():
        rec = JobRecord.model_validate_json(p.read_text(encoding="utf-8"))
        if rec.job_id != job_id:
            raise ValueError(f"{p} belongs to job {rec.job_id}, not {job_id}")
        return rec
    ts = now()
    return JobRecord(job_id=job_id, created_at=ts, updated_at=ts)


def save_record(job_dir: Path, rec: JobRecord) -> None:
    write_json_atomic(job_dir / "job.json", rec.model_dump(mode="json"))
