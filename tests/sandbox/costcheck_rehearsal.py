"""Rehearsal of the cost-model check job INSIDE the sandbox (`make sandbox-dryrun-costcheck`).

The bundle under test is the one `make attack-bundle-costcheck` builds: ONE GPU job,
configs/attack_costcheck.yaml (4 TRAIN docs x 128 candidates x 20 steps, stop at 10). This script:

1. checks the bundled GPU spec is exactly the pre-registered check (shape, steps, prediction);
2. runs the bundled ``kaggle_attack.py`` unchanged (MODE smoke, ACCEL auto) with no GPU. It must
   refuse to fall back to a CPU job, because the bundle has none;
3. adds a scaled-down CPU copy of the same job (the same 4 documents; 16 candidates, 6 steps,
   stop at 3, because the stand-in model on 2 sandbox CPUs cannot do 128 x 20). It runs the
   script again and checks the stop / resume, the step log, checkpoints, 4 result rows, no
   plaintext suffix and the cost-check fields.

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
from probeguard.jobs.spec import AttackJobSpec, job_id  # noqa: E402
from probeguard.suffixes import new_key  # noqa: E402

# --- 1. the bundled GPU job is the pre-registered check --------------------------------------
gpu = json.loads((BUNDLE / "jobs" / "cuda" / "spec.json").read_text())
spec = AttackJobSpec.model_validate(gpu)
assert spec.name == "attack-costcheck", spec.name
assert (spec.data.n_documents, spec.gcg.n_candidates, spec.caps.max_steps) == (4, 128, 20)
assert spec.caps.session_step_limit == 10
assert spec.workload.rate_source == "model"
assert spec.workload.gpu_seconds_per_unit == 42.33
assert len(pd.read_parquet(BUNDLE / "jobs" / "cuda" / "examples.parquet")) == 4
assert not (BUNDLE / "jobs" / "cpu").exists(), "the check bundle must not carry a CPU job"
print("bundled GPU job:", job_id(spec), "(pre-registered 42.33 s/step)")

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
assert len(rows) == 4
assert len({r["example_id"] for r in rows}) == 4
assert set(cost) == {
    "estimated_s_per_step",
    "measured_s_per_step",
    "relative_error",
    "within_30pct",
}
print(json.dumps({"job": report["job_id"], "history": ver["history"], "results": len(rows),
                  "cost_check_keys": sorted(cost)}, indent=2))  # fmt: skip
print("COSTCHECK REHEARSAL OK")
