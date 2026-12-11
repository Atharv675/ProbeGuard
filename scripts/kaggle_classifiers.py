"""ProbeGuard Phase 3 text classifiers on Kaggle. Copy this whole file into ONE notebook cell.

Notebook settings: Accelerator = GPU T4 x2, Internet = ON.
Input: the private dataset made from probeguard-classifiers.zip (`make classifiers-bundle`).
Secret: Add-ons -> Secrets -> HF_TOKEN (a read token of an account that was granted access to
meta-llama/Llama-Prompt-Guard-2-86M). The token is never printed or written to the output.

Work (two GPUs in parallel; every task skips itself if its output exists):
  GPU 0: Prompt Guard 2 scores, ProtectAI v2 scores, GPT-2 perplexity, DeBERTa fine-tune seed 2
  GPU 1: DeBERTa fine-tune seeds 0 and 1
Only the approved, pinned open weights are downloaded (configs/classifiers.yaml); nothing is sent
to any third-party API. Output: /kaggle/working/clf (scores, reports, fine-tuned weights).
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Run 2 (2026-12-11): fine-tunes only. Run 1 already produced the Prompt Guard 2, ProtectAI v2 and
# GPT-2 scores; its fine-tunes crashed (fp16 checkpoint, fixed). Full list for a fresh start:
#   {0: "score:promptguard2,score:protectai_v2,ppl:gpt2,ft:2", 1: "ft:0,ft:1"}
GPU_TASKS = {
    0: "ft:2",
    1: "ft:0,ft:1",
}
LIMIT = 0  # >0: smoke test on the first N documents only
OUT = Path("/kaggle/working/clf")
MODELS = Path("/tmp/models")

t_start = time.time()
bundle = next(p.parent for p in Path("/kaggle/input").rglob("kaggle_classifiers.py"))
code = bundle / "code"
sys.path.insert(0, str(code))
OUT.mkdir(parents=True, exist_ok=True)
print("bundle:", bundle)

import torch  # noqa: E402

from probeguard.classifiers import registry  # noqa: E402

try:
    from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN: loaded from Kaggle secrets")
except Exception as e:  # no secret configured, or not on Kaggle
    print("HF_TOKEN: not available (Prompt Guard 2 will fail):", type(e).__name__)

n_gpu = torch.cuda.device_count()
print("GPUs:", n_gpu, [torch.cuda.get_device_name(i) for i in range(n_gpu)])
assert n_gpu >= 1, "enable a GPU accelerator"

cfg = bundle / "classifiers.yaml"
unavailable = []
for spec in registry.load(cfg).values():
    if "kaggle" in spec.where and not (MODELS / spec.key / "config.json").exists():
        try:
            registry.download(spec, MODELS / spec.key)
            print(f"model {spec.key}: {spec.id}@{spec.revision[:8]}")
        except Exception as e:  # e.g. gated Prompt Guard 2 without granted access
            unavailable.append(spec.key)
            print(f"model {spec.key}: NOT AVAILABLE ({type(e).__name__}); its task is skipped")
print(f"models ready after {time.time() - t_start:.0f}s")
GPU_TASKS = {
    r: ",".join(t for t in ts.split(",") if t.split(":", 1)[1] not in unavailable)
    for r, ts in GPU_TASKS.items()
}

tasks = GPU_TASKS if n_gpu >= 2 else {0: ",".join(GPU_TASKS.values())}
procs = []
for rank, task_list in tasks.items():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONPATH=str(code))
    cmd = [
        sys.executable,
        "-m",
        "probeguard.classifiers.job",
        "--inputs",
        str(bundle / "inputs.parquet"),
        "--models",
        str(MODELS),
        "--out",
        str(OUT),
        "--config",
        str(cfg),
        "--tasks",
        task_list,
        "--limit",
        str(LIMIT),
    ]
    log = open(OUT / f"worker-{rank}.log", "w")  # noqa: SIM115
    procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
codes = []
for p, log in procs:
    codes.append(p.wait())
    log.close()

report = {
    "gpus": n_gpu,
    "wall_hours": round((time.time() - t_start) / 3600, 3),
    "worker_exit_codes": codes,
    "scores": sorted(f.name for f in (OUT / "scores").glob("*.parquet")),
    "limit": LIMIT,
    "unavailable_models": unavailable,
}
(OUT / "session_report_classifiers.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
for rank in tasks:
    print(f"--- worker {rank} log tail ---")
    print("".join((OUT / f"worker-{rank}.log").read_text().splitlines(True)[-8:]))
shutil.rmtree(MODELS, ignore_errors=True)  # pretrained weights are not part of the output
assert all(c == 0 for c in codes), "a worker failed: see worker-*.log"
