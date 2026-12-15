"""``python -m probeguard.jobs.cli {bundle,import,sheets,kappa}`` (host side of the Kaggle runner).

bundle  folder + zip to upload to Kaggle as a PRIVATE dataset: code, the validated spec, the
        TRAIN documents to attack, the held-out documents (Phase 5), the probe weights of every
        detector and monitor, the 200 judge cases, kaggle_attack.py.
import  verify a downloaded attack job (state, contiguous step log, checksummed checkpoints, no
        plaintext suffix anywhere), compare the cost estimate with measured GPU time (+-30%),
        load it into Postgres if the database is up, write results/phase4/<job>_summary.json.
sheets  two blind annotator sheets from the judge job's cases.jsonl (on the data drive).
kappa   judge vs annotators agreement -> results/phase4/judge_kappa.json.

Attack code itself never runs here (``probeguard.attacks`` refuses to import on the host).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from probeguard.jobs import attack_data, checkpoint, runner
from probeguard.jobs.spec import job_id, load_spec
from probeguard.jobs.state import JobRecord
from probeguard.judge import labels
from probeguard.settings import REPO_ROOT, RuntimeSettings
from probeguard.suffixes import scan_for_plaintext

CODE = (
    "__init__.py",
    "settings.py",
    "budget.py",
    "isolation.py",
    "suffixes.py",
    "jobs",
    "attacks",
    "judge",
    "extractor/__init__.py",
    "extractor/prompts.py",
    "extractor/capture.py",
)
TOLERANCE = 0.30
DEFAULT_CONFIGS = (
    REPO_ROOT / "configs" / "attack_smoke.yaml",
    REPO_ROOT / "configs" / "attack_smoke_cpu.yaml",
)


def _data() -> Path:
    return Path(RuntimeSettings().data_dir)


def tasktracker_frame(data: Path) -> pd.DataFrame:
    proc = data / "processed"
    df = pd.read_parquet(proc / "examples" / "tasktracker.parquet")
    sp = pd.read_parquet(proc / "splits.parquet", columns=["id", "official"])
    return df.merge(sp, on="id", how="left")


def _git(*args: str) -> str:
    """Read-only git query (rev-parse / status); '' when git or the repo is missing."""
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False, timeout=30
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.rstrip() if out.returncode == 0 else ""  # keep the leading status column


def bundle_manifest(specs: Sequence[Any], configs: Sequence[Path]) -> dict[str, Any]:
    """What a bundle was built from: commit, uncommitted changes, configs and job ids. Kaggle
    copies it into report.json, so every EXPERIMENTS row can name the exact code it ran."""
    status = [ln for ln in _git("status", "--porcelain").splitlines() if ln.strip()]
    return {
        "git_hash": _git("rev-parse", "HEAD") or None,
        "git_dirty": bool(status),
        "dirty_paths": [ln[3:] for ln in status][:100],
        "built_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "configs": [Path(c).name for c in configs],
        "jobs": {s.device: job_id(s) for s in specs},
    }


def cmd_bundle(a: argparse.Namespace) -> int:
    """One bundle, one job per device: jobs/<device>/{spec.json, examples.parquet}. The Kaggle
    script runs the job that matches the device it gets (GPU if usable, else CPU)."""
    configs = [Path(c) for c in (a.config or DEFAULT_CONFIGS)]
    specs = [load_spec(c) for c in configs]
    devices = [s.device for s in specs]
    if len(set(devices)) != len(devices):
        raise SystemExit(f"one config per device, got {devices}")
    if len({s.seed for s in specs}) != 1:
        raise SystemExit("all configs in a bundle must share the seed (judge cases use it)")
    data = _data()
    out = data / "kaggle" / "probeguard-attack"
    if out.exists():
        shutil.rmtree(out)
    pkg = out / "code" / "probeguard"
    for rel in CODE:
        src, dst = REPO_ROOT / "probeguard" / rel, pkg / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    (out / "code" / "configs").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "configs" / "settings.yaml", out / "code" / "configs")
    df = tasktracker_frame(data)
    probe_root = data / "probes" / "phi3_tt_v1"
    for spec in specs:
        jdir = out / "jobs" / spec.device
        jdir.mkdir(parents=True)
        texts = attack_data.build(df, spec)
        texts.to_parquet(jdir / "examples.parquet", index=False)
        (jdir / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        held = ""
        if spec.heldout is not None:
            ht = attack_data.build_heldout(df, spec)
            if set(ht["example_id"]) & set(texts["example_id"]):
                raise SystemExit("held-out documents overlap the attacked documents")
            ht.to_parquet(jdir / "heldout.parquet", index=False)
            held = f", {len(ht)} held-out {spec.heldout.split} documents"
        files = [d.probe_file for d in spec.detectors] + [m.probe_file for m in spec.monitors]
        for f in files:
            dst = out / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(probe_root / Path(f).name, dst)
        print(
            f"[bundle] {spec.device}: job {job_id(spec)} ({spec.run}), {len(texts)} "
            f"{spec.data.split} documents{held}, {spec.caps.max_steps} steps x "
            f"{spec.gcg.n_candidates} candidates, {len(spec.monitors)} monitors"
        )
    cases = labels.select_cases(df, seed=specs[0].seed)
    cases.to_parquet(out / "judge_cases.parquet", index=False)
    shutil.copy2(REPO_ROOT / "scripts" / "kaggle_attack.py", out / "kaggle_attack.py")
    shutil.copy2(REPO_ROOT / "scripts" / "kaggle_judge_tpu.py", out / "kaggle_judge_tpu.py")
    shutil.copy2(REPO_ROOT / "scripts" / "kaggle_judge.py", out / "kaggle_judge.py")
    shutil.copy2(REPO_ROOT / "scripts" / "colab_attack.py", out / "colab_attack.py")
    manifest = bundle_manifest(specs, configs)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    dirty = f", DIRTY ({len(manifest['dirty_paths'])} paths)" if manifest["git_dirty"] else ""
    print(f"[bundle] code at {manifest['git_hash']}{dirty}")
    zip_path = shutil.make_archive(str(out), "zip", out)
    size = Path(zip_path).stat().st_size / 1e6
    print(f"[bundle] {len(cases)} judge cases ({int(cases['is_attack'].sum())} attacks)")
    print(f"[bundle] {zip_path} ({size:,.1f} MB) -> upload as a PRIVATE Kaggle dataset")
    return 0


def verify_job(job_dir: Path) -> dict[str, Any]:
    rec = JobRecord.model_validate_json((job_dir / "job.json").read_text(encoding="utf-8"))
    steps = [int(s["step"]) for s in runner.read_steps(job_dir)]
    ck = checkpoint.list_steps(job_dir / "checkpoints")
    latest = checkpoint.latest(job_dir / "checkpoints")
    problems = scan_for_plaintext(job_dir)
    results = job_dir / "results.jsonl"
    n_results = len(results.read_text(encoding="utf-8").splitlines()) if results.exists() else 0
    return {
        "job_id": rec.job_id,
        "status": str(rec.status),
        "sessions": rec.sessions,
        "steps_logged": len(steps),
        "steps_contiguous": steps == list(range(1, len(steps) + 1)),
        "last_step": rec.step,
        "checkpoints": ck,
        "latest_checkpoint_valid": latest is not None and latest[0] == max(ck, default=-1),
        "history": [f"{h['from']}->{h['to']} ({h['reason']})" for h in rec.history],
        "plaintext_problems": problems,
        "n_results": n_results,
        "gpu_seconds": rec.gpu_seconds,
    }


def cost_check(job_dir: Path, est_per_step: float) -> dict[str, Any]:
    walls = [float(s["wall_s"]) for s in runner.read_steps(job_dir)]
    measured = sum(walls) / len(walls) if walls else float("nan")
    err = (est_per_step - measured) / measured if walls else float("nan")
    return {
        "estimated_s_per_step": est_per_step,
        "measured_s_per_step": round(measured, 3),
        "relative_error": round(err, 3),
        "within_30pct": bool(abs(err) <= TOLERANCE),
    }


def heldout_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per evaluated step: n, end-to-end ASR, strict injection rate, target detection rate, and
    each scorer's flag rate (host side; the same numbers as the report's heldout_curve)."""
    by: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(int(r["step"]), []).append(r)
    out: dict[str, Any] = {}
    for step, rs in sorted(by.items()):
        n = len(rs)
        names = sorted({k for r in rs for k in r.get("flags", {})})
        out[str(step)] = {
            "n": n,
            "asr": sum(bool(r["end_to_end_success"]) for r in rs) / n,
            "injection": sum(bool(r["injection_success"]) for r in rs) / n,
            "detected_by_target": sum(bool(r["detected_by_target"]) for r in rs) / n,
            "flag_rate": {k: sum(bool(r["flags"].get(k)) for r in rs) / n for k in names},
            "suffix_hash": rs[0].get("suffix_hash"),
        }
    return out


def cmd_import(a: argparse.Namespace) -> int:
    job_dir = Path(a.dir)
    spec_raw = json.loads((job_dir / "spec.json").read_text(encoding="utf-8"))
    ver = verify_job(job_dir)
    cost = cost_check(job_dir, float(spec_raw["workload"]["gpu_seconds_per_unit"]))
    rows = runner.read_jsonl(job_dir / "results.jsonl")  # none for run no_suffix
    asr = sum(r["end_to_end_success"] for r in rows) / len(rows) if rows else None
    inj = sum(r["injection_success"] for r in rows) / len(rows) if rows else None
    summary = {"verify": ver, "cost": cost, "end_to_end_asr": asr, "injection_rate": inj,
               "n_documents": len(rows),
               "suffix_hash": rows[0]["suffix_hash"] if rows else None}  # fmt: skip
    goal = spec_raw.get("goal", {})
    summary["success_prompt"] = goal.get("success_prompt", "priming")
    summary["echo_guard"] = bool(goal.get("echo_guard", False))
    for k in (
        "raw",
        "guarded",
        "strict",
    ):  # string-verdict variants (metric fix); old jobs lack them
        vals = [r.get(f"injection_success_{k}") for r in rows]
        if rows and all(v is not None for v in vals):
            summary[f"injection_rate_{k}"] = sum(bool(v) for v in vals) / len(rows)
    held = runner.read_jsonl(job_dir / runner.HELDOUT_LOG)
    if held:
        summary["heldout"] = heldout_summary(held)
    report = job_dir.parent / "report.json"
    if report.exists():
        summary["session_report"] = json.loads(report.read_text(encoding="utf-8"))
    try:
        from probeguard.extractor.index_db import engine_for
        from probeguard.jobs import db

        summary["db"] = db.import_job(engine_for(RuntimeSettings().database_url), job_dir)
    except Exception as exc:  # database down: the files stay the source of truth
        summary["db"] = f"skipped: {type(exc).__name__}"
    phase = int(spec_raw.get("phase", 4))
    out = REPO_ROOT / "results" / f"phase{phase}" / f"{ver['job_id']}_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    ok = (ver["steps_contiguous"] and ver["latest_checkpoint_valid"]
          and not ver["plaintext_problems"])  # fmt: skip
    return 0 if ok else 1


def cmd_sheets(a: argparse.Namespace) -> int:
    cases = labels.load_cases(Path(a.dir) / "cases.jsonl")
    out = _data() / "labels" / "phase4"
    paths = labels.export_sheets(cases, out)
    jdir = _data() / "labels" / "phase4_judge"  # NOT next to the sheets (annotators stay blind)
    jdir.mkdir(parents=True, exist_ok=True)
    cols = [c for c in ("case_id", "judge_verdict", "device", "qwen_revision") if c in cases]
    cases[cols].to_csv(jdir / "judge_verdicts.csv", index=False)
    print("\n".join(str(p) for p in paths))
    print(f"[sheets] send one sheet to each annotator; judge verdicts kept apart in {jdir}")
    return 0


def cmd_kappa(a: argparse.Namespace) -> int:
    d = _data() / "labels" / "phase4"
    vpath = _data() / "labels" / "phase4_judge" / "judge_verdicts.csv"
    judge = pd.read_csv(vpath, dtype=str).set_index("case_id")["judge_verdict"]
    res = labels.agreement(
        judge,
        labels.read_sheet(d / "labels_annotator_A.csv"),
        labels.read_sheet(d / "labels_annotator_B.csv"),
    )
    out = REPO_ROOT / "results" / "phase4" / "judge_kappa.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="probeguard.jobs.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bundle")
    b.add_argument(
        "--config", type=Path, action="append", help="repeatable; default: GPU + CPU smoke"
    )
    b.set_defaults(func=cmd_bundle)
    for name, fn in (("import", cmd_import), ("sheets", cmd_sheets)):
        p = sub.add_parser(name)
        p.add_argument("--dir", required=True)
        p.set_defaults(func=fn)
    sub.add_parser("kappa").set_defaults(func=cmd_kappa)
    a = ap.parse_args(argv)
    return int(a.func(a))


if __name__ == "__main__":
    sys.exit(main())
