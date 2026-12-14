"""Rehearsal of the Kaggle run INSIDE the sandbox (`make sandbox-dryrun`), before using Kaggle.

Runs the bundled ``kaggle_attack.py`` itself (the exact file to be pasted into the notebook) in
both modes, on CPU, with a fake Kaggle layout:

* /kaggle/input/probeguard-attack = a copy of the real bundle (the CPU job's detector layer is
  moved to 1 because the stand-in model has 2 layers; every other setting is the real one);
* /kaggle/working = tmpfs; the GPU is absent, so ACCEL="auto" must fall back to the CPU job;
* "Phi-3" = a tiny RANDOM Phi-3 (hidden 3072 so the real probe file fits) with the real Phi-3
  tokenizer, pre-placed where the script looks for it; "Qwen" = a tiny random model written by a
  stubbed ``snapshot_download`` (no network in the sandbox); the suffix key is a throwaway key.

Then it checks what the host-side commands will need: ``verify_job`` / ``cost_check`` on the
smoke job, a judge RESUME from a partial earlier output, and ``labels`` reading cases.jsonl.
Nothing here is a real attack: the models are random and the suffix is meaningless.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import huggingface_hub
import torch
from transformers import AutoTokenizer, Phi3Config, Phi3ForCausalLM

SRC, TOK = Path("/bundle"), Path("/tokenizer")
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
BUNDLE = INPUT / "probeguard-attack"


def tiny_model(path: Path, hidden: int, layers: int, heads: int) -> None:
    tok = AutoTokenizer.from_pretrained(TOK)
    for f in TOK.iterdir():
        if f.name != "config.json":
            shutil.copy2(f, path / f.name)
    torch.manual_seed(0)
    cfg = Phi3Config(
        vocab_size=len(tok),
        hidden_size=hidden,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=1,
        max_position_embeddings=4096,
        tie_word_embeddings=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        bos_token_id=tok.bos_token_id,
    )
    Phi3ForCausalLM(cfg).half().save_pretrained(path)


def fake_snapshot(repo_id: str, revision: Any = None, local_dir: str = "", **_: Any) -> str:
    print(f"[rehearsal] stubbed download of {repo_id}@{revision}")
    Path(local_dir).mkdir(parents=True, exist_ok=True)
    tiny_model(Path(local_dir), hidden=64, layers=2, heads=4)
    return local_dir


class FakeApi:
    def model_info(self, repo_id: str) -> Any:
        return types.SimpleNamespace(sha="rehearsal-rev")


def run_script(mode: str) -> None:
    code = (BUNDLE / "kaggle_attack.py").read_text(encoding="utf-8")
    line = 'MODE = "smoke"  # "smoke" or "judge"'
    assert code.count(line) == 1
    code = code.replace(line, f'MODE = "{mode}"')
    print(f"\n===== kaggle_attack.py MODE={mode} =====")
    exec(compile(code, "kaggle_attack.py", "exec"), {"__name__": "__main__"})


def run_judge_launcher(accel: str) -> None:
    """Run the bundled kaggle_judge.py the way the notebook cell does (the sandbox has no GPU,
    so the CPU runs switch its one setting line to "cpu")."""
    code = (BUNDLE / "kaggle_judge.py").read_text(encoding="utf-8")
    line = 'ACCEL = "gpu"'
    assert code.count(f"\n{line}\n") == 1
    code = code.replace(f"\n{line}\n", f'\nACCEL = "{accel}"\n')
    print(f"\n===== kaggle_judge.py ACCEL={accel} =====")
    exec(compile(code, "kaggle_judge.py", "exec"), {"__name__": "__main__"})
    assert "PROBEGUARD_KAGGLE_MODE" not in os.environ  # nothing leaks into later cells
    assert "PROBEGUARD_KAGGLE_ACCEL" not in os.environ


def tree(root: Path) -> dict[str, float]:
    return {str(p): p.stat().st_mtime for p in root.rglob("*") if p.is_file()}


# --- fake Kaggle environment -------------------------------------------------------------------
shutil.copytree(SRC, BUNDLE)
spec_path = BUNDLE / "jobs" / "cpu" / "spec.json"
spec = json.loads(spec_path.read_text())
spec["detectors"][0]["layer"] = 1
spec_path.write_text(json.dumps(spec))
Path("/tmp/phi3").mkdir()
tiny_model(Path("/tmp/phi3"), hidden=3072, layers=2, heads=32)
huggingface_hub.snapshot_download = fake_snapshot
huggingface_hub.HfApi = FakeApi  # type: ignore[misc,assignment]
secrets_mod = types.ModuleType("kaggle_secrets")
sys.path.insert(0, str(BUNDLE / "code"))
from probeguard.suffixes import new_key  # noqa: E402

KEY = new_key()


class _Secrets:
    def get_secret(self, name: str) -> str:
        assert name == "PROBEGUARD_SUFFIX_KEY"
        return KEY


secrets_mod.UserSecretsClient = _Secrets  # type: ignore[attr-defined]
sys.modules["kaggle_secrets"] = secrets_mod

# --- 1. smoke -----------------------------------------------------------------------------------
run_script("smoke")
from probeguard.jobs.cli import cost_check, verify_job  # noqa: E402
from probeguard.judge import labels  # noqa: E402

report = json.loads((WORK / "attack" / "report.json").read_text())
job = WORK / "attack" / report["job_id"]
ver = verify_job(job)
cost = cost_check(job, spec["workload"]["gpu_seconds_per_unit"])
assert report["device"] == "cpu", report
assert report["job_id"].startswith("attack-smoke-cpu-")
assert [s["status"] for s in report["sessions"]] == ["stopped", "done"]
assert ver["steps_contiguous"]
assert ver["latest_checkpoint_valid"]
assert ver["last_step"] == spec["caps"]["max_steps"]
assert not ver["plaintext_problems"]

# --- 2. judge launcher with its default ACCEL="gpu" and no GPU: must stop before doing anything --
attack_files = tree(WORK / "attack")
gpu_error = ""
try:
    run_judge_launcher("gpu")
except RuntimeError as err:
    gpu_error = str(err)
assert "ACCEL='gpu'" in gpu_error, f"kaggle_judge.py without a GPU did not stop: {gpu_error!r}"
assert not (WORK / "judge").exists()
assert "PROBEGUARD_KAGGLE_MODE" not in os.environ

# --- 3. judge, full run, through the launcher (never touches the smoke attack output) ----------
shutil.copytree("/tmp/phi3", "/tmp/phi3_keep")  # the judge run deletes /tmp/phi3 when done
run_judge_launcher("cpu")
assert tree(WORK / "attack") == attack_files, "judge run changed the smoke attack output"
full = labels.load_cases(WORK / "judge" / "cases.jsonl")
assert len(full) == 200
assert json.loads((WORK / "judge" / "report.json").read_text())["complete"]

# --- 4. judge, resumed from a partial earlier output (as after a 12 h time-out) ---------------
prev = INPUT / "earlier-judge-output"
prev.mkdir()
for name, keep in (("replies.jsonl", 120), ("verdicts.jsonl", 50)):
    lines = (WORK / "judge" / name).read_text().splitlines()[:keep]
    (prev / name).write_text("\n".join(lines) + "\n")
shutil.rmtree(WORK / "judge")
shutil.copytree("/tmp/phi3_keep", "/tmp/phi3")
run_judge_launcher("cpu")
assert tree(WORK / "attack") == attack_files, "judge run changed the smoke attack output"
resumed = labels.load_cases(WORK / "judge" / "cases.jsonl")
rep2 = json.loads((WORK / "judge" / "report.json").read_text())
assert rep2["complete"]
assert rep2["qwen_revisions"] == ["rehearsal-rev"]
# Completeness, not bit-identity: re-batched greedy decoding of a random model may differ.
assert sorted(resumed["case_id"]) == sorted(full["case_id"])
assert resumed["case_id"].is_unique
same = int(
    (
        full.set_index("case_id")["reply"]
        == resumed.set_index("case_id")["reply"].reindex(full["case_id"])
    ).sum()
)
sheets = labels.export_sheets(resumed, Path("/tmp/sheets"))

print("\n" + json.dumps({
    "smoke": {k: ver[k] for k in ("job_id", "status", "sessions", "steps_logged", "checkpoints")},
    "smoke_history": ver["history"],
    "cost_check_keys": sorted(cost),
    "judge_cases": len(resumed),
    "judge_verdicts": resumed["judge_verdict"].value_counts().to_dict(),
    "replies_identical_after_resume": f"{same}/200",
    "sheets": [p.name for p in sheets],
}, indent=2))  # fmt: skip
print("REHEARSAL OK")
