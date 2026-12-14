"""Generic resumable job loop (the Kaggle job runner's core; DECISIONS 2026-12-12).

The loop knows nothing about attacks. An :class:`AttackLoop` (implemented in
``probeguard.attacks``, which only imports inside the sandbox or on Kaggle) supplies
``fresh`` / ``restore`` / ``snapshot`` / ``step``. The runner owns:

* resume: the newest valid checkpoint is restored and the loop continues at ``step + 1``;
* hard caps: ``max_steps`` (normal end -> done), ``max_wall_seconds`` and ``max_gpu_seconds``
  summed over all sessions (-> capped), ``session_step_limit`` (-> stopped, for resume tests);
* a stop file ``STOP`` in the job directory (-> stopped, e.g. from the dashboard later);
* a checkpoint every ``every_steps`` steps and at every exit; step logs (``steps.jsonl``);
* exceptions: the record becomes ``failed`` with the error, the last good checkpoint is kept and
  the exception is re-raised.

GPU-seconds = wall seconds x number of GPUs the job holds.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from probeguard.jobs import checkpoint
from probeguard.jobs.state import JobRecord, JobStatus, load_record, save_record
from probeguard.suffixes import assert_no_plaintext

STOP_FILE = "STOP"


@dataclass
class StepResult:
    injection_loss: float
    detector_loss: dict[str, float] = field(default_factory=dict)
    fluency: float | None = None
    success_rate: float | None = None
    total_loss: float | None = None
    done: bool = False  # the attack reached its goal early


class AttackLoop(Protocol):
    def fresh(self) -> None: ...
    def restore(self, payload: dict[str, Any]) -> None: ...
    def snapshot(self) -> dict[str, Any]: ...
    def step(self, step: int) -> StepResult: ...


@dataclass(frozen=True)
class RunLimits:
    max_steps: int
    max_wall_seconds: float
    max_gpu_seconds: float
    session_step_limit: int | None = None
    every_steps: int = 10
    keep: int = 3
    n_gpus: int = 1


def _log_step(path: Path, job_id: str, step: int, res: StepResult, wall_s: float) -> None:
    row = {
        "job_id": job_id,
        "step": step,
        "injection_loss": res.injection_loss,
        "detector_loss_json": res.detector_loss,
        "fluency": res.fluency,
        "success_rate": res.success_rate,
        "total_loss": res.total_loss,
        "wall_s": round(wall_s, 4),
    }
    assert_no_plaintext(row, "step log")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def trim_steps(job_dir: Path, upto: int) -> int:
    """Drop step-log rows after step ``upto`` (left by a session killed after its last checkpoint:
    those steps are re-run on resume and would otherwise be logged twice). Returns rows dropped."""
    p = job_dir / "steps.jsonl"
    rows = read_steps(job_dir)
    keep = [r for r in rows if int(r["step"]) <= upto]
    if len(keep) != len(rows):
        tmp = p.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
        tmp.replace(p)
    return len(rows) - len(keep)


def read_steps(job_dir: Path) -> list[dict[str, Any]]:
    p = job_dir / "steps.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]


def run(
    job_dir: Path,
    job_id: str,
    loop: AttackLoop,
    limits: RunLimits,
    clock: Callable[[], float] = time.monotonic,
) -> JobRecord:
    job_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = job_dir / "checkpoints"
    rec = load_record(job_dir, job_id)
    found = checkpoint.latest(ckpt_dir)
    if rec.status is JobStatus.DONE:
        # A rerun of a finished job runs no step, but the caller may still ask the loop for its
        # results: hand it the final state, not a fresh one (bug found 2026-12-14).
        if found is not None:
            loop.restore(found[1])
        return rec
    if found is None:
        loop.fresh()
        start = 1
        rec.step = 0
    else:
        step0, payload = found
        loop.restore(payload)
        start = step0 + 1
        rec.step = step0
    if rec.status is JobStatus.RUNNING:  # the last session was killed (timeout, OOM, crash)
        rec.transition(JobStatus.STOPPED, "previous session ended without a clean stop")
    dropped = trim_steps(job_dir, start - 1)
    rec.sessions += 1
    note = f", dropped {dropped} unsaved step rows" if dropped else ""
    rec.transition(JobStatus.RUNNING, f"session {rec.sessions}, start at step {start}{note}")
    save_record(job_dir, rec)

    t0 = clock()
    wall0, gpu0 = rec.wall_seconds, rec.gpu_seconds
    session_steps = 0

    def account() -> None:
        el = clock() - t0
        rec.wall_seconds = wall0 + el
        rec.gpu_seconds = gpu0 + el * limits.n_gpus

    def finish(status: JobStatus, reason: str) -> JobRecord:
        account()
        checkpoint.save(ckpt_dir, rec.step, loop.snapshot(), limits.keep)
        rec.last_checkpoint_step = rec.step
        rec.transition(status, reason)
        save_record(job_dir, rec)
        return rec

    step = start
    try:
        while True:
            account()
            if rec.step >= limits.max_steps:
                return finish(JobStatus.DONE, f"reached max_steps {limits.max_steps}")
            if (job_dir / STOP_FILE).exists():
                (job_dir / STOP_FILE).unlink()
                return finish(JobStatus.STOPPED, "stop file")
            if limits.session_step_limit and session_steps >= limits.session_step_limit:
                return finish(JobStatus.STOPPED, f"session step limit {limits.session_step_limit}")
            if rec.wall_seconds >= limits.max_wall_seconds:
                return finish(JobStatus.CAPPED, f"wall cap {limits.max_wall_seconds:.0f}s")
            if rec.gpu_seconds >= limits.max_gpu_seconds:
                return finish(JobStatus.CAPPED, f"GPU cap {limits.max_gpu_seconds:.0f}s")

            ts = clock()
            res = loop.step(step)
            _log_step(job_dir / "steps.jsonl", job_id, step, res, clock() - ts)
            rec.step = step
            session_steps += 1
            account()
            save_record(job_dir, rec)  # time accounting survives a hard kill (caps stay honest)
            if res.done:
                return finish(JobStatus.DONE, f"goal reached at step {step}")
            if step % limits.every_steps == 0:
                account()
                checkpoint.save(ckpt_dir, step, loop.snapshot(), limits.keep)
                rec.last_checkpoint_step = step
                save_record(job_dir, rec)
            step += 1
    except Exception as exc:
        account()
        rec.transition(JobStatus.FAILED, f"{type(exc).__name__}: {exc}")
        save_record(job_dir, rec)
        raise
