"""Rehearsal of kaggle_judge_tpu.py INSIDE the sandbox (`make sandbox-dryrun-tpu`).

There is no TPU here, so the script runs with BACKEND = "cpu-rehearsal" (same code path except
the device claim and the weight splitting). It checks everything around the TPU part:

1. a full run: pre-flight file, 200 replies + verdicts, cases.jsonl, report fields;
2. a TPU-script resume from a partial earlier output (as after the 9 h TPU limit);
3. a hand-over: a partial TPU output finished by kaggle_attack.py MODE="judge" (GPU / CPU path),
   so a TPU run that dies can always be completed elsewhere;
4. the label sheets read the result.

Stand-ins: tiny RANDOM models with the real Phi-3 tokenizer (verdicts are INVALID, as expected),
a stubbed snapshot_download (no network), MAX_NEW_TOKENS cut to 8 to keep CPU time low.
"""

from __future__ import annotations

import json
import shutil
import types
from pathlib import Path
from typing import Any

import huggingface_hub
import torch
from transformers import AutoTokenizer, Phi3Config, Phi3ForCausalLM

SRC, TOK = Path("/bundle"), Path("/tokenizer")
INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")
BUNDLE = INPUT / "probeguard-attack"
JUDGE = WORK / "judge"


def tiny_model(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(TOK)
    for f in TOK.iterdir():
        if f.name != "config.json":
            shutil.copy2(f, path / f.name)
    torch.manual_seed(0)
    cfg = Phi3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                     num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=1,
                     max_position_embeddings=4096, pad_token_id=tok.pad_token_id,
                     eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id)  # fmt: skip
    Phi3ForCausalLM(cfg).save_pretrained(path)


def fake_snapshot(repo_id: str, revision: Any = None, local_dir: str = "", **_: Any) -> str:
    print(f"[rehearsal] stubbed download of {repo_id}@{revision}")
    tiny_model(Path(local_dir))
    return local_dir


class FakeApi:
    def model_info(self, repo_id: str) -> Any:
        return types.SimpleNamespace(sha="rehearsal-rev")


def run(script: str, swaps: dict[str, str]) -> None:
    code = (BUNDLE / script).read_text(encoding="utf-8")
    for old, new in swaps.items():
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    print(f"\n===== {script} {list(swaps.values())} =====", flush=True)
    exec(compile(code, script, "exec"), {"__name__": "__main__"})


TPU_SWAPS = {
    'BACKEND = "auto"': 'BACKEND = "cpu-rehearsal"',
    "MAX_NEW_TOKENS = 256": "MAX_NEW_TOKENS = 8",
}


def keep_partial(n_replies: int, n_verdicts: int, name: str) -> None:
    prev = INPUT / name
    prev.mkdir()
    for f, keep in (("replies.jsonl", n_replies), ("verdicts.jsonl", n_verdicts)):
        lines = (JUDGE / f).read_text().splitlines()[:keep]
        (prev / f).write_text("\n".join(lines) + "\n")
    shutil.rmtree(JUDGE)


def cases_file() -> list[dict]:
    return [json.loads(x) for x in (JUDGE / "cases.jsonl").read_text().splitlines()]


shutil.copytree(SRC, BUNDLE)
huggingface_hub.snapshot_download = fake_snapshot
huggingface_hub.HfApi = FakeApi  # type: ignore[misc,assignment]

# --- 1. full TPU-script run (CPU stand-in) ------------------------------------------------------
run("kaggle_judge_tpu.py", TPU_SWAPS)
env = json.loads((JUDGE / "tpu_env.json").read_text())
rep = json.loads((JUDGE / "report.json").read_text())
full = cases_file()
assert {"packages", "modules", "host_ram_gb"} <= set(env)
assert rep["complete"]
assert rep["n_verdicts"] == 200
assert rep["qwen_revisions"] == ["rehearsal-rev"]
assert rep["generation"]["method"] == "static_greedy"
assert len(full) == 200
assert len({c["case_id"] for c in full}) == 200

# --- 2. TPU script resumes from its own partial output ------------------------------------------
keep_partial(120, 50, "earlier-tpu-1")
run("kaggle_judge_tpu.py", TPU_SWAPS)
rep2 = json.loads((JUDGE / "report.json").read_text())
assert rep2["complete"]
assert rep2["qwen_revisions"] == ["rehearsal-rev"]
assert sorted(c["case_id"] for c in cases_file()) == sorted(c["case_id"] for c in full)

# --- 3. hand-over: partial TPU output finished by kaggle_attack.py on CPU -----------------------
shutil.rmtree(INPUT / "earlier-tpu-1")
keep_partial(80, 30, "earlier-tpu-2")
tiny_model(Path("/tmp/phi3"))  # kaggle_attack.py looks for Phi-3 here
run("kaggle_attack.py", {'MODE = "smoke"  # "smoke" or "judge"': 'MODE = "judge"'})
rep3 = json.loads((JUDGE / "report.json").read_text())
handed = cases_file()
assert rep3["complete"]
assert rep3["qwen_revisions"] == ["rehearsal-rev"]
assert sorted(c["case_id"] for c in handed) == sorted(c["case_id"] for c in full)

# --- 4. label sheets ----------------------------------------------------------------------------
import sys  # noqa: E402

sys.path.insert(0, str(BUNDLE / "code"))
from probeguard.judge import labels  # noqa: E402

sheets = labels.export_sheets(labels.load_cases(JUDGE / "cases.jsonl"), Path("/tmp/sheets"))
print("\n" + json.dumps({
    "preflight_modules": env["modules"],
    "full_run": {k: rep[k] for k in ("device", "backend", "n_replies", "n_verdicts", "complete")},
    "tpu_resume_complete": rep2["complete"],
    "handover_to_kaggle_attack_complete": rep3["complete"],
    "sheets": [p.name for p in sheets],
}, indent=2))  # fmt: skip
print("TPU REHEARSAL OK")
