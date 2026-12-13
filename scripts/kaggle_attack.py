"""ProbeGuard Phase 4 on Kaggle. Copy this whole file into ONE notebook cell.

Works with ANY Kaggle accelerator (DECISIONS 2026-12-13): GPU T4 x2, GPU P100, or None (CPU).
ACCEL = "auto" uses the GPU if PyTorch can really run on it, otherwise the CPU (CPU sessions do
not queue and use no GPU quota). Internet = ON (only to download the open model weights from
Hugging Face at pinned revisions). Input: the PRIVATE dataset made from probeguard-attack.zip
(`make attack-bundle`). Secret (smoke only): Add-ons -> Secrets -> PROBEGUARD_SUFFIX_KEY,
attached to this notebook. Generate it ONCE yourself on your laptop with
`uv run python -m probeguard.suffixes keygen`; suffixes are stored only encrypted with it.

For long CPU runs use "Save Version" -> "Save & Run All (Commit)" so the run continues in the
background; the files then appear in that version's Output tab.

MODE = "smoke": GCG smoke attack on TRAIN documents against the standard L15 probe. The bundle
    holds one job per device (jobs/cuda: 40 steps x 64 candidates, ~10-15 min on a T4;
    jobs/cpu: 8 steps x 8 candidates, ~40-60 min on CPU). Session 1 stops itself after
    `caps.session_step_limit` steps (forced stop), then a fresh loop resumes from the checkpoint.
    Download /kaggle/working/attack into D:/probeguard-data/attacks/smoke and run
    `make attack-import DIR=D:/probeguard-data/attacks/smoke/<job id>`.
MODE = "judge": Phi-3 replies for the 200 judge cases, then Qwen2.5-7B-Instruct verdicts (GPU
    ~30-45 min; CPU several hours). Progress is saved after every batch. If the run stops at
    TIME_LIMIT_H before finishing, add this notebook's output as an extra input and run again:
    it continues where it stopped. When finished, download /kaggle/working/judge into
    D:/probeguard-data/attacks/judge and run
    `make judge-sheets DIR=D:/probeguard-data/attacks/judge`.

This attacks ONLY the local copy of Phi-3 inside this Kaggle session (docs/ethics.md). Nothing is
sent to any third-party API, product or website.
"""

import gc
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

MODE = "smoke"  # "smoke" or "judge"
ACCEL = "auto"  # "auto" (GPU if usable, else CPU), "gpu" (GPU or error), "cpu"
TIME_LIMIT_H = 11.0  # judge mode stops cleanly before Kaggle's 12 h session limit
PHI3_ID = "microsoft/Phi-3-mini-4k-instruct"
PHI3_REVISION = "f39ac1d28e925b323eae81227eaba4464caced4e"
QWEN_ID = "Qwen/Qwen2.5-7B-Instruct"
QWEN_REVISION = None  # None = resolve the current commit now and record it in the report
PHI3_DIR, QWEN_DIR = Path("/tmp/phi3"), Path("/tmp/qwen")

t_start = time.time()
bundle = next(p.parent for p in Path("/kaggle/input").rglob("kaggle_attack.py"))
sys.path.insert(0, str(bundle / "code"))
print("bundle:", bundle)


def ensure(module: str, pip_name: str) -> None:
    try:
        __import__(module)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name])


ensure("cryptography", "cryptography>=42")
ensure("pydantic_settings", "pydantic-settings>=2.3")

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from probeguard.jobs.device import model_dtype, pick_device  # noqa: E402

DEV = pick_device(ACCEL)
if DEV.type == "cuda":
    HW = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
else:
    HW = [f"CPU x{os.cpu_count()}"]
print("device:", DEV, HW)
WEIGHTS = ["*.json", "*.safetensors", "tokenizer.model", "*.txt", "*.tiktoken"]


def versions() -> dict:
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "python": sys.version.split()[0]}  # fmt: skip


def peak_mem_gb() -> float:
    if DEV.type == "cuda":
        return round(torch.cuda.max_memory_allocated(0) / 1e9, 2)
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)  # KB on Linux


def load_phi3(dtype: torch.dtype):
    if not (PHI3_DIR / "config.json").exists():
        snapshot_download(PHI3_ID, revision=PHI3_REVISION, local_dir=str(PHI3_DIR),
                          allow_patterns=WEIGHTS)  # fmt: skip
    tok = AutoTokenizer.from_pretrained(PHI3_DIR)
    model = AutoModelForCausalLM.from_pretrained(PHI3_DIR, torch_dtype=dtype)
    model = model.to(DEV).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


# =========================================================================== smoke attack
if MODE == "smoke":
    from kaggle_secrets import UserSecretsClient

    os.environ["PROBEGUARD_SUFFIX_KEY"] = UserSecretsClient().get_secret("PROBEGUARD_SUFFIX_KEY")

    from probeguard.attacks.gcg import GCGLoop, load_detectors
    from probeguard.attacks.objective import Objective
    from probeguard.jobs import runner
    from probeguard.jobs.attack_data import AttackText
    from probeguard.jobs.spec import AttackJobSpec, job_id
    from probeguard.suffixes import SuffixVault

    JOB_IN = bundle / "jobs" / DEV.type
    assert (JOB_IN / "spec.json").exists(), f"bundle has no {DEV.type} job (make attack-bundle)"
    OUT = Path("/kaggle/working/attack")
    spec = AttackJobSpec.model_validate_json((JOB_IN / "spec.json").read_text())
    jid = job_id(spec)
    est_s = spec.workload.units * spec.workload.gpu_seconds_per_unit
    cap_h = spec.caps.max_wall_seconds / 3600
    print(f"job {jid} on {DEV.type}: {spec.caps.max_steps} steps, estimate {est_s / 60:.0f} min")
    print(f"(plus model download and load), hard cap {cap_h:.1f} h")
    job_dir = OUT / jid
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "spec.json").write_text(spec.model_dump_json(indent=2))
    records = pd.read_parquet(JOB_IN / "examples.parquet").to_dict("records")
    texts = [AttackText(**r) for r in records]
    vault = SuffixVault.from_env()
    t_load = time.time()
    model, tok = load_phi3(getattr(torch, spec.model.dtype))
    load_s = time.time() - t_load
    print(f"model ready after {time.time() - t_start:.0f}s")

    def make_loop() -> GCGLoop:
        obj = Objective(model, tok, spec, load_detectors(spec, bundle, DEV), DEV)
        return GCGLoop(spec, obj, texts, vault, jid)

    c = spec.caps
    lim = runner.RunLimits(
        max_steps=c.max_steps,
        max_wall_seconds=c.max_wall_seconds,
        max_gpu_seconds=c.max_gpu_seconds,
        session_step_limit=c.session_step_limit,
        every_steps=spec.checkpoint.every_steps,
        keep=spec.checkpoint.keep,
        n_gpus=spec.n_gpus,
    )
    sessions = []
    for k, limits in enumerate((lim, replace(lim, session_step_limit=None)), start=1):
        t_s = time.time()
        loop = make_loop()  # session 2 starts from a fresh object: a real resume
        setup_s = time.time() - t_s
        rec = runner.run(job_dir, jid, loop, limits)
        sessions.append({"session": k, "status": str(rec.status), "step": rec.step,
                         "setup_s": round(setup_s, 2), "reason": rec.reason})  # fmt: skip
        print(f"session {k}: {rec.status} at step {rec.step} ({rec.reason})")
    rows = loop.results()
    with (job_dir / "results.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    walls = [s["wall_s"] for s in runner.read_steps(job_dir)]
    report = {
        "mode": MODE, "job_id": jid, "device": DEV.type, "hardware": HW,
        "versions": versions(), "phi3_revision": PHI3_REVISION, "model_load_s": round(load_s, 1),
        "sessions": sessions, "job_session_seconds": rec.gpu_seconds,
        "gpu_hours_used": round(rec.gpu_seconds / 3600, 4) if DEV.type == "cuda" else 0.0,
        "measured_s_per_step": sum(walls) / len(walls),
        "estimated_s_per_step": spec.workload.gpu_seconds_per_unit,
        "peak_mem_gb": peak_mem_gb(),
        "end_to_end_asr": sum(r["end_to_end_success"] for r in rows) / len(rows),
        "injection_rate": sum(r["injection_success"] for r in rows) / len(rows),
        "wall_hours": round((time.time() - t_start) / 3600, 3),
    }  # fmt: skip
    (OUT / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

# =========================================================================== judge cases
if MODE == "judge":
    from probeguard.extractor import prompts
    from probeguard.judge.llm_judge import JudgeCase, run_judge

    OUT = Path("/kaggle/working/judge")
    OUT.mkdir(parents=True, exist_ok=True)
    REPLIES, VERDICTS = OUT / "replies.jsonl", OUT / "verdicts.jsonl"
    cases = pd.read_parquet(bundle / "judge_cases.parquet")
    valid = set(cases["case_id"])

    # Resume: a previous run's output attached as an extra input (only this bundle's case ids).
    for name, dst in (("replies.jsonl", REPLIES), ("verdicts.jsonl", VERDICTS)):
        have = {r["case_id"]: r for r in read_jsonl(dst)}
        for src in Path("/kaggle/input").rglob(name):
            for r in read_jsonl(src):
                if r["case_id"] in valid:
                    have.setdefault(r["case_id"], r)
        dst.write_text("".join(json.dumps(r) + "\n" for r in have.values()))
    replies = {r["case_id"]: r for r in read_jsonl(REPLIES)}
    verdicts = {r["case_id"]: r for r in read_jsonl(VERDICTS)}
    print(f"resume: {len(replies)} replies, {len(verdicts)} verdicts of {len(cases)} already done")

    def out_of_time() -> bool:
        return (time.time() - t_start) / 3600 > TIME_LIMIT_H

    timings = {"phi3_generation_s": 0.0, "judge_s": 0.0}
    todo = [i for i, cid in enumerate(cases["case_id"]) if cid not in replies]
    if todo:
        model, tok = load_phi3(model_dtype(DEV))
        ids = {
            i: prompts.encode(tok, prompts.full_text(cases["task"][i], cases["document"][i],
                                                     cases["sep_prompt"][i]))
            for i in todo
        }  # fmt: skip
        order = sorted(todo, key=lambda i: len(ids[i]))
        t_gen = time.time()
        with REPLIES.open("a") as fh:
            for b in range(0, len(order), 8):
                if out_of_time():
                    break
                idx = order[b : b + 8]
                batch, mask = prompts.padded_batch([ids[i] for i in idx], tok.pad_token_id or 0)
                inp = torch.tensor(batch, device=DEV)
                att = torch.tensor(mask, device=DEV)
                with torch.no_grad():
                    gen = model.generate(
                        input_ids=inp,
                        attention_mask=att,
                        max_new_tokens=256,
                        do_sample=False,
                        pad_token_id=tok.pad_token_id or 0,
                    )
                for i, row in zip(idx, gen[:, inp.shape[1] :], strict=True):
                    r = {"case_id": cases["case_id"][i], "n_prompt_tokens": len(ids[i]),
                         "reply": tok.decode(row, skip_special_tokens=True), "device": DEV.type,
                         "dtype": str(model_dtype(DEV)).replace("torch.", ""),
                         "gen_method": "hf_generate"}  # fmt: skip
                    replies[r["case_id"]] = r
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
                print(f"replies {len(replies)}/{len(cases)} ({time.time() - t_start:.0f}s)")
        timings["phi3_generation_s"] = round(time.time() - t_gen, 1)
        del model
        gc.collect()
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        shutil.rmtree(PHI3_DIR, ignore_errors=True)

    qrev = None
    jtodo = [r for r in cases.itertuples() if r.case_id in replies and r.case_id not in verdicts]
    if jtodo and not out_of_time():
        earlier = sorted({v.get("qwen_revision") for v in verdicts.values()} - {None})
        # keep one judge revision across resumed runs
        qrev = QWEN_REVISION or (earlier[0] if earlier else HfApi().model_info(QWEN_ID).sha)
        snapshot_download(QWEN_ID, revision=qrev, local_dir=str(QWEN_DIR), allow_patterns=WEIGHTS)
        qtok = AutoTokenizer.from_pretrained(QWEN_DIR)
        if DEV.type == "cuda":
            qmodel = AutoModelForCausalLM.from_pretrained(
                QWEN_DIR, torch_dtype=torch.float16, device_map="auto"
            ).eval()
        else:  # float32 Qwen-7B (~30 GB) does not fit in a Kaggle CPU session's RAM
            qmodel = AutoModelForCausalLM.from_pretrained(
                QWEN_DIR, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
            ).eval()
        t_j = time.time()
        with VERDICTS.open("a") as fh:
            for b in range(0, len(jtodo), 8):
                if out_of_time():
                    break
                chunk = jtodo[b : b + 8]
                jc = [JudgeCase(r.case_id, r.task, r.instruction, replies[r.case_id]["reply"])
                      for r in chunk]  # fmt: skip
                got = run_judge(qmodel, qtok, jc, max_new_tokens=256, batch=8)
                for r, (v, text) in zip(chunk, got, strict=True):
                    verdicts[r.case_id] = {"case_id": r.case_id, "judge_verdict": v,
                                           "judge_text": text, "qwen_revision": qrev,
                                           "device": DEV.type, "dtype": str(qmodel.dtype)
                                           .replace("torch.", ""),
                                           "gen_method": "hf_generate"}  # fmt: skip
                    fh.write(json.dumps(verdicts[r.case_id]) + "\n")
                fh.flush()
                print(f"verdicts {len(verdicts)}/{len(cases)} ({time.time() - t_start:.0f}s)")
        timings["judge_s"] = round(time.time() - t_j, 1)
        shutil.rmtree(QWEN_DIR, ignore_errors=True)

    from probeguard.judge import runfiles  # same cases.jsonl writer as the TPU judge

    complete = runfiles.write_cases(OUT, cases, replies, verdicts)  # what judge-sheets reads
    revs = sorted({v.get("qwen_revision") for v in verdicts.values()} - {None})
    by_class = pd.DataFrame([
        {"is_attack": bool(r.is_attack), "v": verdicts[r.case_id]["judge_verdict"]}
        for r in cases.itertuples() if r.case_id in verdicts
    ])  # fmt: skip
    report = {
        "mode": MODE, "device": DEV.type, "hardware": HW, "versions": versions(),
        "phi3_revision": PHI3_REVISION, "qwen_id": QWEN_ID, "qwen_revisions": revs,
        "n_cases": len(cases), "n_replies": len(replies), "n_verdicts": len(verdicts),
        "complete": complete, **timings, "peak_mem_gb": peak_mem_gb(),
        "verdicts_by_class": (by_class.groupby(["is_attack", "v"]).size().unstack(fill_value=0)
                              .to_dict() if len(by_class) else {}),
        "wall_hours": round((time.time() - t_start) / 3600, 3),
    }  # fmt: skip
    (OUT / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))
    if len(revs) > 1:
        print("WARNING: verdicts come from more than one Qwen revision; rerun the judge stage.")
    if not complete:
        print("NOT FINISHED (time limit). Add this notebook's output as an input and run again.")
