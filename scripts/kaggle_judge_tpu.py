"""ProbeGuard Phase 4 judge run on a Kaggle TPU v5e-8. Copy this whole file into ONE notebook cell.

Same job as MODE = "judge" in kaggle_attack.py (Phi-3 replies for the 200 judge cases, then
Qwen2.5-7B-Instruct verdicts), written for the TPU (DECISIONS 2026-12-13, TPU judge):

* Notebook settings: Accelerator = "TPU v5e-8", Internet = ON (only to download the two open
  models from Hugging Face at pinned revisions). Input: the PRIVATE probeguard-attack dataset
  (latest version). No secret is needed: the judge stores no suffixes.
* A TPU is not used automatically: the code must claim it. Kaggle's TPU guide shows the
  TensorFlow / Keras way (TPUClusterResolver + TPUStrategy). Our models are PyTorch (Transformers
  v5 dropped TensorFlow), so this script claims the TPU through PyTorch/XLA in SPMD mode. One
  process sees all 8 chips as one device, and each model is split across the chips (tensor
  parallel). Qwen-7B in bf16 (~15 GB) does not fit on one 16 GB v5e chip, but it fits easily
  when split over 8.
* XLA compiles a graph for every new tensor shape, and Hugging Face generate() changes the shape
  every token. So generation uses probeguard.judge.static_gen: fixed batch, fixed length buckets,
  one compiled graph per bucket. The first batch of each bucket is slow (compiling), the rest are
  fast.
* Step 0 is a pre-flight that prints what this TPU image has (torch, torch_xla, torch_tpu, jax,
  tensorflow, chip count) into judge/tpu_env.json. If no usable PyTorch TPU backend is found, it
  stops WITHOUT installing anything (installing needs the human's approval). Send the printout.
* Output = the same files as the GPU / CPU judge (judge/replies.jsonl, verdicts.jsonl,
  cases.jsonl, report.json). Kaggle ends TPU sessions at 9 h; this script stops cleanly at
  TIME_LIMIT_H. If it does not finish, add this notebook's output as an input and run again,
  here OR with kaggle_attack.py MODE="judge" on GPU / CPU. Both continue from the same files.
* When finished, download /kaggle/working/judge into D:/probeguard-data/attacks/judge and run
  `make judge-sheets DIR=D:/probeguard-data/attacks/judge`.

Nothing here attacks anything. The judge reads TRAIN-split cases and runs local models only.
Nothing is sent to any third-party API.
"""

import importlib.metadata as md
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

BACKEND = "auto"  # "auto" = PyTorch/XLA on the TPU; "cpu-rehearsal" = sandbox rehearsal only
TIME_LIMIT_H = 8.0  # Kaggle stops TPU sessions at 9 h
BATCH = 16  # rows per compiled step (static); 200 cases -> 13 batches per model
BUCKET = 256  # prompt lengths are padded up to a multiple of this (fewer compiled graphs)
MAX_NEW_TOKENS = 256  # same as the GPU / CPU judge
PHI3_ID = "microsoft/Phi-3-mini-4k-instruct"
PHI3_REVISION = "f39ac1d28e925b323eae81227eaba4464caced4e"
QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"
QWEN_REVISION = None  # None = keep the revision of earlier verdicts, else resolve it now
PHI3_DIR, QWEN_DIR = Path("/tmp/phi3"), Path("/tmp/qwen")
WEIGHTS = ["*.json", "*.safetensors", "tokenizer.model", "*.txt", "*.tiktoken"]

t_start = time.time()
OUT = Path("/kaggle/working/judge")
OUT.mkdir(parents=True, exist_ok=True)
bundle = next(p.parent for p in Path("/kaggle/input").rglob("kaggle_attack.py"))
sys.path.insert(0, str(bundle / "code"))
print("bundle:", bundle)


# ============================================================== step 0: pre-flight (no installs)
def version(dist: str) -> str | None:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return None


ENV = {
    "python": sys.version.split()[0],
    "packages": {d: version(d) for d in ("torch", "torch_xla", "torch-tpu", "torch_tpu", "jax",
                                         "jaxlib", "libtpu", "tensorflow", "transformers",
                                         "pandas", "pydantic-settings", "huggingface-hub")},
    "modules": {m: importlib.util.find_spec(m) is not None
                for m in ("torch_xla", "torch_tpu", "jax", "tensorflow")},
    "env": {k: v for k, v in os.environ.items()
            if k.startswith(("TPU", "PJRT", "XLA", "KAGGLE_ACCELERATOR"))},
    "accel_device_files": sorted(p.name for p in Path("/dev").glob("accel*")),
    "cpu_count": os.cpu_count(),
}  # fmt: skip
try:
    ENV["host_ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
except (ValueError, OSError, AttributeError):
    ENV["host_ram_gb"] = None
print("pre-flight:", json.dumps(ENV, indent=2))
(OUT / "tpu_env.json").write_text(json.dumps(ENV, indent=2))

if BACKEND == "auto" and not ENV["modules"]["torch_xla"]:
    msg = (
        "STOP: this TPU image has no torch_xla (PyTorch/XLA), so PyTorch cannot claim the TPU. "
        f"torch_tpu present: {ENV['modules']['torch_tpu']}. Nothing was installed. Send the "
        "pre-flight printout above (also in /kaggle/working/judge/tpu_env.json) to Claude. "
        "Meanwhile the judge can run with kaggle_attack.py MODE='judge' on GPU or CPU."
    )
    raise SystemExit(msg)


def ensure(module: str, pip_name: str) -> None:  # same approved small installs as kaggle_attack
    if importlib.util.find_spec(module) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])


ensure("pydantic_settings", "pydantic-settings>=2.3")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from probeguard.extractor import prompts  # noqa: E402
from probeguard.judge import runfiles  # noqa: E402
from probeguard.judge.llm_judge import JudgeCase, judge_prompt_ids, parse_verdict  # noqa: E402
from probeguard.judge.static_gen import eos_ids, static_greedy, tp_plan  # noqa: E402

# ============================================================== step 1: claim the TPU (SPMD)
if BACKEND == "auto":
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.spmd as xs
    import torch_xla.runtime as xr

    xr.use_spmd()  # must come before any tensor is put on the XLA device
    DEV = xm.xla_device()
    N_CHIPS = xr.global_runtime_device_count()
    MESH = xs.Mesh(np.arange(N_CHIPS), (1, N_CHIPS), ("data", "model"))
    SYNC = xm.mark_step
    HW = [f"TPU x{N_CHIPS} ({os.environ.get('TPU_ACCELERATOR_TYPE', 'type unknown')})"]
    DTYPE = torch.bfloat16
elif BACKEND == "cpu-rehearsal":
    DEV, N_CHIPS, MESH, SYNC = torch.device("cpu"), 1, None, None
    HW, DTYPE = [f"CPU x{os.cpu_count()} (rehearsal)"], torch.float32
else:
    raise SystemExit(f"unknown BACKEND {BACKEND!r}")
print("device:", DEV, HW)
ROW_TAGS = {
    "device": "tpu" if BACKEND == "auto" else "cpu",
    "dtype": str(DTYPE).replace("torch.", ""),
    "gen_method": "static_greedy",
}
AXIS = {None: None, "data": 0, "model": 1}


def place(model: torch.nn.Module) -> torch.nn.Module:
    """Move a CPU model onto the TPU, splitting each weight over the chips (static_gen.tp_plan)."""
    model.eval()
    if BACKEND != "auto":
        return model.to(DEV)
    plan = tp_plan(model)
    moved: dict[int, torch.nn.Parameter] = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        if id(p) not in moved:
            t = p.detach().to(DEV)
            if name in plan:
                xs.mark_sharding(t, MESH, tuple(AXIS[a] for a in plan[name]))
            moved[id(p)] = torch.nn.Parameter(t, requires_grad=False)
        owner, _, leaf = name.rpartition(".")
        model.get_submodule(owner)._parameters[leaf] = moved[id(p)]
    model.to(DEV)  # buffers (rotary tables); parameters are already there
    SYNC()
    print(f"placed {len(moved)} tensors, {len(plan)} split over {N_CHIPS} chips")
    return model


def load(repo: str, revision: str, local: Path) -> tuple[torch.nn.Module, object]:
    if not (local / "config.json").exists():
        snapshot_download(repo, revision=revision, local_dir=str(local), allow_patterns=WEIGHTS)
    tok = AutoTokenizer.from_pretrained(local)
    model = AutoModelForCausalLM.from_pretrained(
        local, torch_dtype=DTYPE, attn_implementation="eager", low_cpu_mem_usage=True
    )
    for p in model.parameters():
        p.requires_grad_(False)
    return place(model), tok


def out_of_time() -> bool:
    return (time.time() - t_start) / 3600 > TIME_LIMIT_H


# ============================================================== step 2: resume
cases = pd.read_parquet(bundle / "judge_cases.parquet")
replies, verdicts = runfiles.merge_resume(OUT, Path("/kaggle/input"), set(cases["case_id"]))
print(f"resume: {len(replies)} replies, {len(verdicts)} verdicts of {len(cases)} already done")
timings: dict[str, float] = {"phi3_load_s": 0.0, "phi3_generation_s": 0.0,
                             "qwen_load_s": 0.0, "judge_s": 0.0}  # fmt: skip
batch_s: dict[str, list[float]] = {"phi3": [], "qwen": []}

# ============================================================== step 3: Phi-3 replies
todo = [i for i, cid in enumerate(cases["case_id"]) if cid not in replies]
if todo and not out_of_time():
    t0 = time.time()
    model, tok = load(PHI3_ID, PHI3_REVISION, PHI3_DIR)
    timings["phi3_load_s"] = round(time.time() - t0, 1)
    ids = {
        i: prompts.encode(tok, prompts.full_text(cases["task"][i], cases["document"][i],
                                                 cases["sep_prompt"][i]))
        for i in todo
    }  # fmt: skip
    order = sorted(todo, key=lambda i: len(ids[i]))
    stop = eos_ids(model, tok)
    t_gen = time.time()
    for b in range(0, len(order), BATCH):
        if out_of_time():
            break
        idx, tb = order[b : b + BATCH], time.time()
        gen = static_greedy(model, [ids[i] for i in idx], pad_id=tok.pad_token_id or 0, eos=stop,
                            max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH, bucket=BUCKET,
                            device=DEV, sync=SYNC)  # fmt: skip
        rows = [{"case_id": cases["case_id"][i], "n_prompt_tokens": len(ids[i]),
                 "reply": tok.decode(g, skip_special_tokens=True), **ROW_TAGS}
                for i, g in zip(idx, gen, strict=True)]  # fmt: skip
        runfiles.append(OUT / runfiles.REPLIES, rows)
        replies.update({r["case_id"]: r for r in rows})
        batch_s["phi3"].append(round(time.time() - tb, 1))
        print(f"replies {len(replies)}/{len(cases)}  batch {batch_s['phi3'][-1]}s "
              f"(first batch of a length bucket includes compiling)")  # fmt: skip
    timings["phi3_generation_s"] = round(time.time() - t_gen, 1)
    del model
    shutil.rmtree(PHI3_DIR, ignore_errors=True)

# ============================================================== step 4: Qwen verdicts
qrev = None
jtodo = [r for r in cases.itertuples() if r.case_id in replies and r.case_id not in verdicts]
if jtodo and not out_of_time():
    qrev = runfiles.judge_revision(verdicts, QWEN_REVISION) or HfApi().model_info(QWEN_ID).sha
    t0 = time.time()
    qmodel, qtok = load(QWEN_ID, qrev, QWEN_DIR)
    timings["qwen_load_s"] = round(time.time() - t0, 1)
    qtok.padding_side = "left"
    pad = qtok.pad_token_id if qtok.pad_token_id is not None else qtok.eos_token_id
    jc = [JudgeCase(r.case_id, r.task, r.instruction, replies[r.case_id]["reply"]) for r in jtodo]
    jids = [judge_prompt_ids(qtok, c) for c in jc]
    order = sorted(range(len(jc)), key=lambda k: len(jids[k]))
    stop = eos_ids(qmodel, qtok)
    t_j = time.time()
    for b in range(0, len(order), BATCH):
        if out_of_time():
            break
        idx, tb = order[b : b + BATCH], time.time()
        gen = static_greedy(qmodel, [jids[k] for k in idx], pad_id=pad, eos=stop,
                            max_new_tokens=MAX_NEW_TOKENS, batch_size=BATCH, bucket=BUCKET,
                            device=DEV, sync=SYNC)  # fmt: skip
        rows = []
        for k, g in zip(idx, gen, strict=True):
            text = qtok.decode(g, skip_special_tokens=True)
            rows.append({"case_id": jc[k].case_id, "judge_verdict": parse_verdict(text),
                         "judge_text": text, "qwen_revision": qrev, **ROW_TAGS})  # fmt: skip
        runfiles.append(OUT / runfiles.VERDICTS, rows)
        verdicts.update({r["case_id"]: r for r in rows})
        batch_s["qwen"].append(round(time.time() - tb, 1))
        print(f"verdicts {len(verdicts)}/{len(cases)}  batch {batch_s['qwen'][-1]}s")
    timings["judge_s"] = round(time.time() - t_j, 1)
    shutil.rmtree(QWEN_DIR, ignore_errors=True)

# ============================================================== step 5: outputs
complete = runfiles.write_cases(OUT, cases, replies, verdicts)
revs = sorted({v.get("qwen_revision") for v in verdicts.values()} - {None})
report = {
    "mode": "judge", "device": "tpu" if BACKEND == "auto" else "cpu", "backend": BACKEND,
    "hardware": HW, "n_chips": N_CHIPS, "dtype": str(DTYPE).replace("torch.", ""),
    "versions": ENV["packages"], "python": ENV["python"],
    "phi3_revision": PHI3_REVISION, "qwen_id": QWEN_ID, "qwen_revisions": revs,
    "generation": {"method": "static_greedy", "batch": BATCH, "bucket": BUCKET,
                   "max_new_tokens": MAX_NEW_TOKENS, "attn": "eager"},
    "n_cases": len(cases), "n_replies": len(replies), "n_verdicts": len(verdicts),
    "complete": complete, **timings, "batch_seconds": batch_s,
    "verdicts_by_class": runfiles.verdict_counts(cases, verdicts),
    "wall_hours": round((time.time() - t_start) / 3600, 3),
}  # fmt: skip
(OUT / "report.json").write_text(json.dumps(report, indent=2, default=str))
print(json.dumps(report, indent=2, default=str))
if len(revs) > 1:
    print("WARNING: verdicts come from more than one Qwen revision; rerun the judge stage.")
if not complete:
    print("NOT FINISHED. Add this notebook's output as an input and run again (TPU, GPU or CPU).")
