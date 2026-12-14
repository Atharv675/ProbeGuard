"""Rehearsal of the Colab attack launcher INSIDE the sandbox (`make sandbox-dryrun-colab`).

It runs the EXACT cell printed in scripts/colab_attack.py (taken from the bundled copy) against
a zip of the bundle in /content, with a stand-in ``google.colab.userdata`` that hands out a
throwaway suffix key:

1. as bundled (ACCEL "gpu", a GPU-only bundle) with no GPU: it must stop before any job starts;
2. with a scaled-down CPU copy of the same job and ACCEL "auto" (the only edit, made inside the
   rehearsal zip): stop at 3, resume, done at 6, one result row per document, valid
   checkpoints, no plaintext suffix, report platform "colab", the output zip for download, and
   the launcher's environment variables removed afterwards. It then runs the cell a SECOND time
   to check that a rerun resumes the finished job instead of starting over.

Models are tiny and RANDOM with the real Phi-3 tokenizer. Nothing here is a real attack.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import types
import zipfile
from pathlib import Path

import torch
from transformers import AutoTokenizer, Phi3Config, Phi3ForCausalLM

SRC, TOK = Path("/bundle"), Path("/tokenizer")
CONTENT = Path("/content")
ZIP = CONTENT / "probeguard-attack.zip"
WORK = CONTENT / "pg_working"
LAUNCHER_ENV = ("PROBEGUARD_KAGGLE_MODE", "PROBEGUARD_KAGGLE_ACCEL", "PROBEGUARD_INPUT_ROOT",
                "PROBEGUARD_WORK_ROOT", "PROBEGUARD_SECRETS")  # fmt: skip


def documented_cell() -> str:
    text = (SRC / "colab_attack.py").read_text(encoding="utf-8")
    return text.split("--- cell ---\n", 1)[1].split("--- end cell ---", 1)[0]


def zip_dir(src: Path, dst: Path) -> None:
    with zipfile.ZipFile(dst, "w") as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(src))


def run_cell() -> None:
    exec(compile(documented_cell(), "colab-cell", "exec"), {"__name__": "__main__"})


def tiny_model(path: Path) -> None:
    tok = AutoTokenizer.from_pretrained(TOK)
    for f in TOK.iterdir():
        if f.name != "config.json":
            shutil.copy2(f, path / f.name)
    torch.manual_seed(0)
    cfg = Phi3Config(
        vocab_size=len(tok), hidden_size=3072, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=32, num_key_value_heads=1, max_position_embeddings=4096,
        tie_word_embeddings=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
    )  # fmt: skip
    Phi3ForCausalLM(cfg).half().save_pretrained(path)


# --- stand-in Colab secrets (throwaway key) ----------------------------------------------------
sys.path.insert(0, str(SRC / "code"))
from probeguard.jobs.cli import cost_check, verify_job  # noqa: E402
from probeguard.jobs.spec import AttackJobSpec, job_id  # noqa: E402
from probeguard.suffixes import new_key  # noqa: E402

KEY = new_key()
asked: list[str] = []


def _get(name: str) -> str:
    asked.append(name)
    return KEY


colab = types.ModuleType("google.colab")
colab.userdata = types.SimpleNamespace(get=_get)  # type: ignore[attr-defined]
try:
    import google  # a real namespace package may exist (protobuf); keep it
except ImportError:
    google = types.ModuleType("google")  # type: ignore[assignment]
    sys.modules["google"] = google
google.colab = colab  # type: ignore[attr-defined]
sys.modules["google.colab"] = colab
Path("/tmp/phi3").mkdir()
tiny_model(Path("/tmp/phi3"))

gpu = json.loads((SRC / "jobs" / "cuda" / "spec.json").read_text())
spec = AttackJobSpec.model_validate(gpu)
print("bundled GPU job:", job_id(spec))

# --- 1. as bundled, no GPU: must stop before any job starts ------------------------------------
zip_dir(SRC, ZIP)
err = ""
try:
    run_cell()
except (RuntimeError, SystemExit, AssertionError) as e:
    err = str(e)
assert "ACCEL='gpu'" in err, f"ran without a GPU: {err!r}"
assert not (WORK / "attack").exists() or not list((WORK / "attack").glob("attack-*"))
assert not any(k in os.environ for k in LAUNCHER_ENV), "launcher left its settings behind"
print("no-GPU run stopped before any job started: OK")

# --- 2. scaled-down CPU copy, ACCEL auto ------------------------------------------------------
stage = Path("/tmp/stage")
shutil.copytree(SRC, stage)
launcher = stage / "colab_attack.py"
text = launcher.read_text(encoding="utf-8")
assert text.count('\nACCEL = "gpu"\n') == 1
launcher.write_text(text.replace('\nACCEL = "gpu"\n', '\nACCEL = "auto"\n'), encoding="utf-8")
cpu = json.loads(json.dumps(gpu))
cpu["device"] = "cpu"
cpu["model"]["dtype"] = "float32"
cpu["detectors"][0]["layer"] = 1  # the stand-in has 2 layers
cpu["gcg"].update(n_candidates=16, candidate_batch=16, eval_every=3, max_new_tokens=16)
cpu["caps"].update(max_steps=6, session_step_limit=3, max_gpu_seconds=7200, max_wall_seconds=7200)
cpu["workload"].update(units=6)
cpu["checkpoint"]["every_steps"] = 1
AttackJobSpec.model_validate(cpu)
(stage / "jobs" / "cpu").mkdir()
(stage / "jobs" / "cpu" / "spec.json").write_text(json.dumps(cpu))
shutil.copy2(stage / "jobs" / "cuda" / "examples.parquet", stage / "jobs" / "cpu")
ZIP.unlink()
zip_dir(stage, ZIP)
run_cell()

assert asked == ["PROBEGUARD_SUFFIX_KEY"], asked
assert not any(k in os.environ for k in LAUNCHER_ENV), "launcher left its settings behind"
out_zip = CONTENT / "probeguard-attack-output.zip"
assert out_zip.exists()
names = zipfile.ZipFile(out_zip).namelist()
assert "attack/report.json" in names, names[:10]
report = json.loads((WORK / "attack" / "report.json").read_text())
job = WORK / "attack" / report["job_id"]
ver = verify_job(job)
rows = [json.loads(x) for x in (job / "results.jsonl").read_text().splitlines() if x]
assert report["platform"] == "colab"
assert report["device"] == "cpu"
assert [(s["status"], s["step"]) for s in report["sessions"]] == [("stopped", 3), ("done", 6)]
assert ver["steps_contiguous"]
assert ver["latest_checkpoint_valid"]
assert ver["last_step"] == 6
assert not ver["plaintext_problems"]
assert len(rows) == spec.data.n_documents
assert all(r["success_prompt"] == spec.goal.success_prompt for r in rows)
assert set(cost_check(job, cpu["workload"]["gpu_seconds_per_unit"])) == {
    "estimated_s_per_step", "measured_s_per_step", "relative_error", "within_30pct"}  # fmt: skip
assert all(n.startswith("attack/") for n in names)

# --- 3. a rerun of the same cell resumes the finished job, it does not start over -------------
# every reply is stored encrypted, bound to job + document, readable with the job's key
from probeguard.attacks.gcg import reply_context  # noqa: E402
from probeguard.suffixes import SuffixVault  # noqa: E402

vault = SuffixVault.from_env({"PROBEGUARD_SUFFIX_KEY": KEY})
for r in rows:
    reply = vault.decrypt(r["reply_enc"], reply_context(report["job_id"], r["example_id"]))
    assert len(reply) == r["reply_chars"]

steps_before = (job / "steps.jsonl").read_text()
results_before = (job / "results.jsonl").read_text()
report_before = (WORK / "attack" / "report.json").read_text()
run_cell()
assert (job / "steps.jsonl").read_text() == steps_before, "rerun repeated finished steps"
assert (job / "results.jsonl").read_text() == results_before, "rerun changed the results"
assert (WORK / "attack" / "report.json").read_text() == report_before, "rerun replaced the report"
print(json.dumps({"job": report["job_id"], "history": ver["history"], "results": len(rows),
                  "output_zip_files": len(names)}, indent=2))  # fmt: skip
print("COLAB REHEARSAL OK")
