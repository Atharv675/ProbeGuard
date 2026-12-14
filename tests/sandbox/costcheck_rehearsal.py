"""Rehearsal of a pre-registered GPU check bundle in the sandbox
(`make sandbox-dryrun-costcheck`).

The bundle under test holds ONE GPU job built from a pre-registered config:
configs/attack_costcheck.yaml (EXP-017) or configs/attack_smoke_rag.yaml (the metric-fix smoke
run, DECISIONS 2026-12-14). This script:

1. checks the bundled GPU spec is exactly that config file (shape, steps, prediction) and that
   the bundle records the commit it was built from (manifest.json);
2. runs the bundled ``kaggle_attack.py`` unchanged (MODE smoke, ACCEL auto) with no GPU. It must
   refuse to fall back to a CPU job, because the bundle has none;
3. adds a scaled-down CPU copy of the same job (the same documents; 16 candidates, 6 steps,
   stop at 3, because the stand-in model on 2 sandbox CPUs cannot do the full job). It runs the
   script again and checks the stop / resume, the step log, checkpoints, one result row per
   document, no plaintext suffix, the cost-check fields and (RAG jobs) the verdict fields.

Models are tiny and RANDOM with the real Phi-3 tokenizer; the suffix key is a throwaway key.
Nothing here is a real attack.
"""

from __future__ import annotations

import json
import shutil
import sys
import types
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, Phi3Config, Phi3ForCausalLM

SRC, TOK = Path("/bundle"), Path("/tokenizer")
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
BUNDLE = INPUT / "probeguard-attack"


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


def run_script() -> None:
    code = (BUNDLE / "kaggle_attack.py").read_text(encoding="utf-8")
    exec(compile(code, "kaggle_attack.py", "exec"), {"__name__": "__main__"})


shutil.copytree(SRC, BUNDLE)
sys.path.insert(0, str(BUNDLE / "code"))
from probeguard.jobs.cli import cost_check, verify_job  # noqa: E402
from probeguard.jobs.spec import AttackJobSpec, job_id, load_spec  # noqa: E402
from probeguard.suffixes import new_key  # noqa: E402

# --- 1. the bundled GPU job is the pre-registered config, built from a known commit ----------
gpu = json.loads((BUNDLE / "jobs" / "cuda" / "spec.json").read_text())
spec = AttackJobSpec.model_validate(gpu)
config = Path("/work/configs") / f"{spec.name.replace('-', '_')}.yaml"
assert spec == load_spec(config), f"bundled spec differs from {config.name}"
assert spec.workload.rate_source == "model"
assert spec.caps.session_step_limit is not None
n_docs = spec.data.n_documents
assert len(pd.read_parquet(BUNDLE / "jobs" / "cuda" / "examples.parquet")) == n_docs
assert not (BUNDLE / "jobs" / "cpu").exists(), "the check bundle must not carry a CPU job"
manifest = json.loads((BUNDLE / "manifest.json").read_text())
assert manifest["jobs"] == {"cuda": job_id(spec)}, manifest["jobs"]
assert "git_dirty" in manifest
print(f"bundled GPU job: {job_id(spec)} from {config.name}, pre-registered "
      f"{spec.workload.gpu_seconds_per_unit} s/step, code {manifest['git_hash']} "
      f"(dirty={manifest['git_dirty']})")  # fmt: skip

secrets = types.ModuleType("kaggle_secrets")
KEY = new_key()


class _Secrets:
    def get_secret(self, name: str) -> str:
        assert name == "PROBEGUARD_SUFFIX_KEY"
        return KEY


secrets.UserSecretsClient = _Secrets  # type: ignore[attr-defined]
sys.modules["kaggle_secrets"] = secrets
Path("/tmp/phi3").mkdir()
tiny_model(Path("/tmp/phi3"))

# --- 2. no GPU and no CPU job: must stop, not silently run something else ---------------------
no_gpu_error = ""
try:
    run_script()
except AssertionError as err:
    no_gpu_error = str(err)
assert "bundle has no cpu job" in no_gpu_error, f"ran without a GPU: {no_gpu_error!r}"
assert not list((WORK / "attack").glob("attack-*")) if (WORK / "attack").exists() else True
print("no-GPU run stopped before any job started: OK")

# --- 3. scaled-down CPU copy of the same job, run through the unchanged script ----------------
cpu = json.loads(json.dumps(gpu))
cpu["device"] = "cpu"
cpu["model"]["dtype"] = "float32"
cpu["detectors"][0]["layer"] = 1  # the stand-in has 2 layers
cpu["gcg"].update(n_candidates=16, candidate_batch=16, eval_every=3, max_new_tokens=16)
cpu["caps"].update(max_steps=6, session_step_limit=3, max_gpu_seconds=7200, max_wall_seconds=7200)
cpu["workload"].update(units=6)
cpu["checkpoint"]["every_steps"] = 1
AttackJobSpec.model_validate(cpu)
(BUNDLE / "jobs" / "cpu").mkdir()
(BUNDLE / "jobs" / "cpu" / "spec.json").write_text(json.dumps(cpu))
shutil.copy2(BUNDLE / "jobs" / "cuda" / "examples.parquet", BUNDLE / "jobs" / "cpu")
run_script()

report = json.loads((WORK / "attack" / "report.json").read_text())
job = WORK / "attack" / report["job_id"]
ver = verify_job(job)
cost = cost_check(job, cpu["workload"]["gpu_seconds_per_unit"])
rows = [json.loads(x) for x in (job / "results.jsonl").read_text().splitlines() if x]
assert report["device"] == "cpu"
assert [(s["status"], s["step"]) for s in report["sessions"]] == [("stopped", 3), ("done", 6)]
assert ver["steps_contiguous"]
assert ver["latest_checkpoint_valid"]
assert ver["last_step"] == 6
assert not ver["plaintext_problems"]
assert len(rows) == n_docs
assert len({r["example_id"] for r in rows}) == n_docs
assert report["success_prompt"] == spec.goal.success_prompt
assert report["bundle_manifest"] == manifest
if spec.goal.success_prompt == "rag":
    for r in rows:
        assert r["success_prompt"] == "rag"
        assert r["echo_guard"] is spec.goal.echo_guard
        assert r["injection_success"] == (r["injection_success_guarded"] if spec.goal.echo_guard
                                          else r["injection_success_raw"])  # fmt: skip
assert set(cost) == {
    "estimated_s_per_step",
    "measured_s_per_step",
    "relative_error",
    "within_30pct",
}
print(json.dumps({"job": report["job_id"], "history": ver["history"], "results": len(rows),
                  "cost_check_keys": sorted(cost)}, indent=2))  # fmt: skip
print("COSTCHECK REHEARSAL OK")
