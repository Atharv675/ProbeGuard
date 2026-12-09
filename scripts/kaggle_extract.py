"""ProbeGuard Phase 2 extraction on Kaggle. Copy this whole file into ONE notebook cell.

Notebook settings: Accelerator = GPU T4 x2, Internet = ON, Persistence off is fine.
Input: the private dataset made from probeguard-extract.zip (`make kaggle-bundle`).

Run 1: MODE = "calib" (about 15-25 min). Download /kaggle/working/acts (Output tab) into
       D:/probeguard-data/activations/phi3_tt_v1/sessions/calib, then run
       `make extract-calib-report` locally and send the numbers back before the main run.
Run k: MODE = "main", SESSION = 0, 1, 2, ... (one notebook version per session in plan.json).
       Use "Save Version -> Save & Run All" so it runs unattended; it stops itself at MAX_HOURS.

Only local, open weights (Phi-3-mini, MIT) are downloaded here, from Hugging Face, at the pinned
revision. Nothing is sent to any third-party API.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MODE = "calib"  # "calib" or "main"
SESSION = 0  # main only
MAX_HOURS = 10.0  # hard cap for the workers (Kaggle kills sessions at 12 h)
MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"
REVISION = "f39ac1d28e925b323eae81227eaba4464caced4e"
LAYERS = "0,1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31"
BATCH_TOKENS = 8192
OUT = Path("/kaggle/working/acts")
MODEL_DIR = Path("/tmp/phi3")

t_start = time.time()
bundle = next(p.parent for p in Path("/kaggle/input").rglob("kaggle_extract.py"))
code = bundle / "code"
sys.path.insert(0, str(code))
plan_dir = bundle / "plan" / ("calib" if MODE == "calib" else "main")
inputs = bundle / "plan" / "inputs.parquet"
OUT.mkdir(parents=True, exist_ok=True)
print("bundle:", bundle, "| plan:", plan_dir)

import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

n_gpu = torch.cuda.device_count()
print("GPUs:", n_gpu, [torch.cuda.get_device_name(i) for i in range(n_gpu)])
assert n_gpu >= 1, "enable a GPU accelerator"

if not (MODEL_DIR / "config.json").exists():
    snapshot_download(
        MODEL_ID,
        revision=REVISION,
        local_dir=str(MODEL_DIR),
        allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
    )
print(f"model ready after {time.time() - t_start:.0f}s")

if MODE == "calib":
    # Prefill reuse vs two-pass + determinism on real Phi-3, 32 calibration prompts (GPU 0).
    import pandas as pd

    from probeguard.extractor import prompts, run, selfcheck

    model, tok = run.load_model(str(MODEL_DIR), None, "float16", "cuda:0")
    ex = pd.read_parquet(plan_dir / "plan_examples.parquet")
    inp = pd.read_parquet(inputs).set_index("id").loc[list(ex["id"][:32])]
    texts = [
        prompts.full_text(t, d, s)
        for t, d, s in zip(inp["task"], inp["doc"], inp["sep_prompt"], strict=True)
    ]
    rep = selfcheck.prefill_vs_two_pass(model, tok, texts, [int(x) for x in LAYERS.split(",")])
    rep["versions"] = run.versions()
    (OUT / "prefill_check.json").write_text(json.dumps(rep, indent=2))
    print("prefill check:", json.dumps(rep))
    del model
    torch.cuda.empty_cache()

procs = []
for rank in range(n_gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(rank), PYTHONPATH=str(code))
    cmd = [
        sys.executable,
        "-m",
        "probeguard.extractor.run",
        "--plan",
        str(plan_dir),
        "--inputs",
        str(inputs),
        "--out",
        str(OUT),
        "--model",
        str(MODEL_DIR),
        "--model-id",
        MODEL_ID,
        "--revision",
        REVISION,
        "--layers",
        LAYERS,
        "--rank",
        str(rank),
        "--world",
        str(n_gpu),
        "--max-hours",
        str(MAX_HOURS - (time.time() - t_start) / 3600 - 0.25),
        "--batch-tokens",
        str(BATCH_TOKENS),
    ]
    if MODE == "main":
        cmd += ["--session", str(SESSION)]
    log = open(OUT / f"worker-{rank}.log", "w")  # noqa: SIM115
    procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
codes = []
for p, log in procs:
    codes.append(p.wait())
    log.close()

size_gb = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e9
report = {
    "mode": MODE,
    "session": SESSION if MODE == "main" else None,
    "gpus": n_gpu,
    "wall_hours": round((time.time() - t_start) / 3600, 3),
    "worker_exit_codes": codes,
    "output_gb": round(size_gb, 2),
}
(OUT / f"session_report_{MODE}_{SESSION}.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
for rank in range(n_gpu):
    print(f"--- worker {rank} log tail ---")
    print("".join((OUT / f"worker-{rank}.log").read_text().splitlines(True)[-5:]))
shutil.rmtree(MODEL_DIR, ignore_errors=True)  # keep only activations in the output
assert all(c == 0 for c in codes), "a worker failed: see worker-*.log"
