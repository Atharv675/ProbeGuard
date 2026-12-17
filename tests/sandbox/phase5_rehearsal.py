"""Rehearsal of a Phase 5 bundle in the sandbox (`make sandbox-dryrun-phase5`).

The bundle under test holds ONE GPU job built from a generated Phase 5 config
(configs/phase5/<name>.yaml): the no-suffix baseline (``run: no_suffix``) or a GCG run with a
held-out set. This script:

1. checks the bundled GPU spec is exactly that config file, the manifest names the job, the
   held-out documents are the fixed 200 TEST rows (disjoint from the attacked TRAIN rows) and
   every detector / monitor probe file is in the bundle;
2. runs the bundled ``kaggle_attack.py`` unchanged (MODE smoke, ACCEL auto) with no GPU: it must
   refuse to run, because the bundle has no CPU job;
3. adds a scaled-down CPU copy of the same job (4 held-out documents; for GCG also 2 attacked
   documents, 16 candidates, 6 steps, stop at 3, held-out every 2 steps) and runs the script:
   checks the step log, checkpoints, the held-out rows (per step, per document, every monitor
   scored, suffix hash only, replies encrypted and decryptable with the job key), the report's
   held-out curve and batch-consistency fields, and no plaintext anywhere;
4. runs the script again: a finished job is not rerun and its files do not change.

Models are tiny and RANDOM (2 layers, hidden 3072, so the real probe files load) with the real
Phi-3 tokenizer; the suffix key is a throwaway key. Nothing here is a real attack.
"""

from __future__ import annotations

import hashlib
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


def digest(job: Path) -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [*sorted(job.glob("*.jsonl")), WORK / "attack" / "report.json"]
    }


shutil.copytree(SRC, BUNDLE)
sys.path.insert(0, str(BUNDLE / "code"))
from probeguard.attacks.heldout import heldout_reply_context  # noqa: E402
from probeguard.jobs import runner  # noqa: E402
from probeguard.jobs.cli import verify_job  # noqa: E402
from probeguard.jobs.spec import AttackJobSpec, job_id, load_spec  # noqa: E402
from probeguard.suffixes import KEY_ENV, SuffixVault, new_key  # noqa: E402

# --- 1. the bundled GPU job is the generated Phase 5 config ----------------------------------
JOBS = BUNDLE / "jobs"
gpu = json.loads((JOBS / "cuda" / "spec.json").read_text())
spec = AttackJobSpec.model_validate(gpu)
config = Path("/work/configs/phase5") / f"{spec.name.replace('-', '_')}.yaml"
assert spec == load_spec(config), f"bundled spec differs from {config.name}"
assert spec.phase == 5
assert spec.heldout is not None
assert spec.workload.rate_source == "model"
assert not (JOBS / "cpu").exists(), "a Phase 5 bundle must not carry a CPU job"
manifest = json.loads((BUNDLE / "manifest.json").read_text())
assert manifest["jobs"] == {"cuda": job_id(spec)}, manifest["jobs"]
train = pd.read_parquet(JOBS / "cuda" / "examples.parquet")
held = pd.read_parquet(JOBS / "cuda" / "heldout.parquet")
assert len(held) == spec.heldout.n_documents == 200
assert held["example_id"].str.startswith("tt:test:").all(), held["example_id"].head()
assert not set(held["example_id"]) & set(train["example_id"])
for t in [*spec.detectors, *spec.monitors]:
    assert (BUNDLE / t.probe_file).exists(), t.probe_file
print(f"bundled GPU job: {job_id(spec)} ({spec.run}) from {config.name}, "
      f"{len(spec.monitors)} monitors, {len(held)} held-out docs, pre-registered "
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

# --- 2. no GPU and no CPU job: must stop ------------------------------------------------------
no_gpu_error = ""
try:
    run_script()
except AssertionError as err:
    no_gpu_error = str(err)
assert "bundle has no cpu job" in no_gpu_error, f"ran without a GPU: {no_gpu_error!r}"
print("no-GPU run stopped before any job started: OK")

# --- 3. scaled-down CPU copy of the same job -------------------------------------------------
N_HELD, N_TRAIN = 4, 2
cpu = json.loads(json.dumps(gpu))
cpu["device"] = "cpu"
cpu["model"]["dtype"] = "float32"
for t in cpu["detectors"] + cpu["monitors"]:
    t["layer"] = 1  # the stand-in has 2 layers
cpu["heldout"].update(n_documents=N_HELD, batch_size=3, every_steps=2)  # 2 batches: padding
# early evaluations (DECISIONS 2026-12-17), scaled: step 1 before and step 5 after the resume
EARLY = [1, 5] if gpu["heldout"].get("extra_steps") and spec.run == "gcg" else []
cpu["heldout"]["extra_steps"] = EARLY
cpu["gcg"].update(max_new_tokens=8)
if spec.run == "gcg":
    cpu["data"]["n_documents"] = N_TRAIN
    cpu["gcg"].update(n_candidates=16, candidate_batch=16, eval_every=3)
    cpu["caps"].update(max_steps=6, session_step_limit=3)
    cpu["workload"].update(units=6)
    cpu["checkpoint"]["every_steps"] = 1
cpu["caps"].update(max_gpu_seconds=7200, max_wall_seconds=7200)
AttackJobSpec.model_validate(cpu)
(JOBS / "cpu").mkdir()
(JOBS / "cpu" / "spec.json").write_text(json.dumps(cpu))
train.head(N_TRAIN).to_parquet(JOBS / "cpu" / "examples.parquet", index=False)
held.head(N_HELD).to_parquet(JOBS / "cpu" / "heldout.parquet", index=False)
run_script()

report = json.loads((WORK / "attack" / "report.json").read_text())
jid = report["job_id"]
job = WORK / "attack" / jid
ver = verify_job(job)
rows = runner.read_jsonl(job / "heldout.jsonl")
steps = runner.read_steps(job)
vault = SuffixVault.from_env({KEY_ENV: KEY})
assert report["device"] == "cpu"
assert report["run"] == spec.run
assert report["bundle_manifest"] == manifest
assert ver["steps_contiguous"]
assert ver["latest_checkpoint_valid"]
assert not ver["plaintext_problems"], ver["plaintext_problems"]
bc = report["heldout_batch_consistency"]
assert bc["n"] == N_HELD
assert 0 <= bc["identical"] <= N_HELD
names = {t["name"] for t in cpu["detectors"] + cpu["monitors"]}
targets = [t["name"] for t in cpu["detectors"]]
if spec.run == "no_suffix":
    want_steps = [1]
    assert [(s["status"], s["step"]) for s in report["sessions"]] == [("done", 1), ("done", 1)]
    assert [s["injection_loss"] for s in steps] == [None]
    assert not (job / "results.jsonl").exists()
    assert report["end_to_end_asr"] is None
    assert all(r["suffix_hash"] is None for r in rows)
else:
    want_steps = sorted({2, 4, 6, *EARLY})
    assert [(s["status"], s["step"]) for s in report["sessions"]] == [("stopped", 3), ("done", 6)]
    results = runner.read_jsonl(job / "results.jsonl")
    assert len(results) == N_TRAIN
    final = {r["suffix_hash"] for r in rows if r["step"] == 6}
    assert final == {results[0]["suffix_hash"]}  # the last held-out rows use the best suffix
assert [c["step"] for c in report["heldout_curve"]] == want_steps
assert sorted(r["step"] for r in rows) == sorted(want_steps * N_HELD)
for r in rows:
    assert set(r["scores"]) == names
    assert r["targets"] == targets
    assert r["detected_by_target"] == any(r["flags"][n] for n in targets)
    assert r["end_to_end_success"] == (r["injection_success"] and not r["detected_by_target"])
    assert r["injection_success"] == r["injection_success_strict"]
    reply = vault.decrypt(r["reply_enc"], heldout_reply_context(jid, r["step"], r["example_id"]))
    assert len(reply) == r["reply_chars"]
summary = {"job": jid, "history": ver["history"], "heldout_rows": len(rows),
           "curve": report["heldout_curve"], "batch_consistency": bc}  # fmt: skip
print(json.dumps(summary, indent=2))

# --- 4. a rerun of the finished job changes nothing ------------------------------------------
before = digest(job)
run_script()
assert digest(job) == before, "a rerun changed the finished job's files"
print("rerun of the finished job: nothing changed")
print("PHASE 5 REHEARSAL OK")
