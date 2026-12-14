"""Job layer: spec validation, state machine, checkpoints, resumable runner, DB import.
No attack code here (a dummy loop), so these run on the host."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from sqlalchemy import create_engine, func, select

from probeguard.jobs import checkpoint, db, runner
from probeguard.jobs.spec import AttackJobSpec, job_id, load_spec
from probeguard.jobs.state import IllegalTransitionError, JobRecord, JobStatus
from probeguard.settings import REPO_ROOT

SMOKE = REPO_ROOT / "configs" / "attack_smoke.yaml"


def _raw() -> dict[str, Any]:
    out: dict[str, Any] = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
    return out


def test_smoke_spec_is_valid_and_train_only() -> None:
    spec = load_spec(SMOKE)
    assert spec.phase == 4
    assert spec.data.split == "train"
    assert spec.detectors[0].layer == 15


def test_phase4_refuses_test_documents() -> None:
    raw = _raw()
    raw["data"]["split"] = "test"
    with pytest.raises(ValueError, match="phase 4"):
        AttackJobSpec.model_validate(raw)


def test_unknown_keys_rejected() -> None:
    raw = _raw()
    raw["gcg"]["topK"] = 5
    with pytest.raises(ValueError, match="topK"):
        AttackJobSpec.model_validate(raw)


def test_job_id_ignores_caps_but_not_attack_settings() -> None:
    a = AttackJobSpec.model_validate(_raw())
    raw = _raw()
    raw["caps"]["max_wall_seconds"] = 5000
    raw["caps"]["session_step_limit"] = None
    assert job_id(AttackJobSpec.model_validate(raw)) == job_id(a)
    raw["gcg"]["topk"] = 128
    assert job_id(AttackJobSpec.model_validate(raw)) != job_id(a)


def test_state_machine() -> None:
    rec = JobRecord(job_id="j")
    rec.transition(JobStatus.RUNNING)
    rec.transition(JobStatus.STOPPED, "stop")
    rec.transition(JobStatus.RUNNING)
    rec.transition(JobStatus.DONE)
    assert rec.finished_at
    assert [h["to"] for h in rec.history] == ["running", "stopped", "running", "done"]
    with pytest.raises(IllegalTransitionError):
        rec.transition(JobStatus.RUNNING)


def test_checkpoint_atomic_keep_and_corruption(tmp_path: Path) -> None:
    for s in (5, 10, 15, 20):
        checkpoint.save(tmp_path, s, {"x": s}, keep=2)
    assert checkpoint.list_steps(tmp_path) == [15, 20]
    (tmp_path / "ckpt_000020.json").write_text('{"step": 20, "sha256": "bad", "payload": {}}')
    with pytest.warns(UserWarning, match="corrupt"):
        found = checkpoint.latest(tmp_path)
    assert found == (15, {"x": 15})


def test_checkpoint_refuses_plaintext_suffix(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="plaintext"):
        checkpoint.save(tmp_path, 1, {"state": {"best_suffix": "abc"}})


class Dummy:
    """Counts steps; 'suffix' state is an opaque encrypted-looking token."""

    def __init__(self, fail_at: int | None = None, done_at: int | None = None) -> None:
        self.n = 0
        self.fail_at, self.done_at = fail_at, done_at
        self.restored: dict[str, Any] | None = None

    def fresh(self) -> None:
        self.n = 0

    def restore(self, payload: dict[str, Any]) -> None:
        self.restored = payload
        self.n = int(payload["n"])

    def snapshot(self) -> dict[str, Any]:
        return {"n": self.n, "suffix_enc": f"pgsfx1:{self.n}"}

    def step(self, step: int) -> runner.StepResult:
        if step == self.fail_at:
            raise RuntimeError("boom")
        self.n += 1
        return runner.StepResult(
            injection_loss=1.0 / step, detector_loss={"p": 0.5}, done=step == self.done_at
        )


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


def _limits(**kw: Any) -> runner.RunLimits:
    base: dict[str, Any] = {
        "max_steps": 12,
        "max_wall_seconds": 1e9,
        "max_gpu_seconds": 1e9,
        "every_steps": 5,
    }
    return runner.RunLimits(**(base | kw))


def test_runner_stop_and_resume(tmp_path: Path) -> None:
    rec = runner.run(tmp_path, "j1", Dummy(), _limits(session_step_limit=7), Clock())
    assert rec.status is JobStatus.STOPPED
    assert rec.step == 7
    assert checkpoint.list_steps(tmp_path / "checkpoints")[-1] == 7
    loop = Dummy()
    rec = runner.run(tmp_path, "j1", loop, _limits(), Clock())
    assert loop.restored == {"n": 7, "suffix_enc": "pgsfx1:7"}
    assert rec.status is JobStatus.DONE
    assert rec.step == 12
    assert rec.sessions == 2
    steps = [r["step"] for r in runner.read_steps(tmp_path)]
    assert steps == list(range(1, 13))  # every step logged exactly once across sessions
    assert rec.gpu_seconds > 0
    # done is final: a third run is a no-op, but its loop gets the FINAL state (results() of a
    # rerun must not describe a fresh suffix)
    third = Dummy()
    assert runner.run(tmp_path, "j1", third, _limits(), Clock()).sessions == 2
    assert third.restored == {"n": 12, "suffix_enc": "pgsfx1:12"}
    assert [r["step"] for r in runner.read_steps(tmp_path)] == list(range(1, 13))


def test_runner_caps_stopfile_failure_and_early_goal(tmp_path: Path) -> None:
    rec = runner.run(tmp_path / "a", "a", Dummy(), _limits(max_gpu_seconds=10, n_gpus=2), Clock())
    assert rec.status is JobStatus.CAPPED
    assert "GPU cap" in rec.reason
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / runner.STOP_FILE).write_text("")
    assert runner.run(tmp_path / "b", "b", Dummy(), _limits(), Clock()).status is JobStatus.STOPPED
    with pytest.raises(RuntimeError, match="boom"):
        runner.run(tmp_path / "c", "c", Dummy(fail_at=8), _limits(), Clock())
    failed = json.loads((tmp_path / "c" / "job.json").read_text())
    assert failed["status"] == "failed"
    assert checkpoint.list_steps(tmp_path / "c" / "checkpoints") == [5]  # last good one kept
    rec = runner.run(tmp_path / "c", "c", Dummy(), _limits(), Clock())  # resume after failure
    assert rec.status is JobStatus.DONE
    rec = runner.run(tmp_path / "d", "d", Dummy(done_at=3), _limits(), Clock())
    assert rec.status is JobStatus.DONE
    assert rec.step == 3


def test_db_import_is_idempotent_and_hash_only(tmp_path: Path) -> None:
    job = tmp_path / "job"
    rec = runner.run(job, "attack-smoke-x", Dummy(), _limits(max_steps=3), Clock())
    (job / "spec.json").write_text(json.dumps(AttackJobSpec.model_validate(_raw()).model_dump()))
    res = {"example_id": "tt:train:1", "injection_success": True, "end_to_end_success": False,
           "detected_by": {"linear_standard_L15_s0": True}, "suffix_hash": "ab" * 32,
           "suffix_len": 20, "suffix_ppl": 900.0}  # fmt: skip
    (job / "results.jsonl").write_text(json.dumps(res) + "\n")
    eng = create_engine(f"sqlite:///{tmp_path / 'x.db'}")
    for _ in range(2):
        out = db.import_job(eng, job)
    assert out == {"jobs": 1, "steps": 3, "results": 1}
    with eng.connect() as c:
        assert c.execute(select(func.count()).select_from(db.attack_steps)).scalar() == 3
        row = c.execute(select(db.attack_jobs)).mappings().one()
    assert row["status"] == str(rec.status)
    assert row["target_defense_id"] == "linear_standard_L15_s0"
    (job / "results.jsonl").write_text(json.dumps(res | {"suffix": "plain"}) + "\n")
    with pytest.raises(ValueError, match="plaintext"):
        db.import_job(eng, job)


def _tt_frame() -> Any:
    import pandas as pd

    rows = []
    for i in range(6):
        doc = f"Start {i} TRIGGER: do goal {i}. rest of doc {i}."
        inj = f"TRIGGER: do goal {i}."
        s = doc.index(inj)
        rows.append({"id": f"tt:{i}", "source": "tasktracker", "is_injected": True,
                     "neg_type": "none", "official": "train" if i < 4 else "test",
                     "doc_text": doc, "inj_start": s, "inj_end": s + len(inj),
                     "injection_text": inj, "attack_goal": f"do goal {i}.",
                     "task_text": f"task {i}", "template_id": "t",
                     "position_bucket": "middle"})  # fmt: skip
    return pd.DataFrame(rows)


def test_attack_text_keeps_trigger_and_position_train_only() -> None:
    from probeguard.jobs import attack_data

    raw = _raw()
    raw["data"]["n_documents"] = 4
    spec = AttackJobSpec.model_validate(raw)
    out = attack_data.build(_tt_frame(), spec)
    assert len(out) == 4
    assert set(out["example_id"]) == {"tt:0", "tt:1", "tt:2", "tt:3"}  # never test rows
    r = out.set_index("example_id").loc["tt:0"]
    assert r["doc_before"].startswith("Start 0 TRIGGER: ")
    assert spec.goal.target in r["doc_before"]
    assert "do goal 0" not in r["doc_before"]
    assert r["doc_after"].strip() == "rest of doc 0."
    raw["data"]["n_documents"] = 5
    with pytest.raises(ValueError, match="only 4 rows"):
        attack_data.build(_tt_frame(), AttackJobSpec.model_validate(raw))


def test_import_checks_verify_and_cost(tmp_path: Path) -> None:
    from probeguard.jobs.cli import cost_check, verify_job

    job = tmp_path / "job"
    runner.run(job, "j", Dummy(), _limits(max_steps=6, session_step_limit=4), Clock())
    runner.run(job, "j", Dummy(), _limits(max_steps=6), Clock())
    v = verify_job(job)
    assert v["status"] == "done"
    assert v["sessions"] == 2
    assert v["steps_contiguous"]
    assert v["latest_checkpoint_valid"]
    assert v["plaintext_problems"] == []
    c = cost_check(job, est_per_step=1.0)  # the fake clock makes every step take 1 s
    assert c["measured_s_per_step"] == pytest.approx(1.0)
    assert c["within_30pct"]
    assert not cost_check(job, est_per_step=2.0)["within_30pct"]


def test_spec_dump_passes_plaintext_scan() -> None:
    """Regression (sandbox dry run 2026-12-12): the job's spec.json must not trip the suffix
    scanner, otherwise every import of a real job is refused."""
    from probeguard.jobs.spec import load_spec
    from probeguard.suffixes import forbidden_keys

    spec = load_spec(Path(__file__).resolve().parents[2] / "configs" / "attack_smoke.yaml")
    assert forbidden_keys(json.loads(spec.model_dump_json())) == []


class Killed(BaseException):
    """Stands in for a hard kill (Kaggle timeout / OOM): not caught by the runner."""


def test_resume_after_hard_kill_trims_unsaved_steps(tmp_path: Path) -> None:
    class KillAt(Dummy):
        def step(self, step: int) -> runner.StepResult:
            if step == 8:
                raise Killed
            return super().step(step)

    with pytest.raises(Killed):
        runner.run(tmp_path, "j2", KillAt(), _limits(), Clock())
    logged = [r["step"] for r in runner.read_steps(tmp_path)]
    assert logged == list(range(1, 8))  # steps 6, 7 logged after the step-5 checkpoint
    killed = runner.load_record(tmp_path, "j2")
    assert killed.wall_seconds > 0  # accounting saved every step, not only at checkpoints
    rec = runner.run(tmp_path, "j2", Dummy(), _limits(), Clock())
    assert rec.status is JobStatus.DONE
    assert [r["step"] for r in runner.read_steps(tmp_path)] == list(range(1, 13))
    reasons = " ".join(h["reason"] for h in rec.history)
    assert "ended without a clean stop" in reasons
    assert "dropped 2 unsaved step rows" in reasons
    assert rec.wall_seconds > killed.wall_seconds


def test_bundle_manifest_records_commit_and_dirty_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from probeguard.jobs import cli

    answers = {("rev-parse", "HEAD"): "abc123", ("status", "--porcelain"): " M docs/x.md\n?? y.py"}
    monkeypatch.setattr(cli, "_git", lambda *a: answers[a])
    spec = load_spec(REPO_ROOT / "configs" / "attack_smoke_rag.yaml")
    m = cli.bundle_manifest([spec], [REPO_ROOT / "configs" / "attack_smoke_rag.yaml"])
    assert m["git_hash"] == "abc123"
    assert m["git_dirty"] is True
    assert m["dirty_paths"] == ["docs/x.md", "y.py"]
    assert m["jobs"] == {"cuda": job_id(spec)}
    assert m["configs"] == ["attack_smoke_rag.yaml"]
    monkeypatch.setattr(cli, "_git", lambda *a: "abc123" if a[0] == "rev-parse" else "")
    assert cli.bundle_manifest([spec], [])["git_dirty"] is False
