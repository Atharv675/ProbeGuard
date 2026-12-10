"""Extraction worker: fill the missing shards of one session, under a hard time cap.

One worker per GPU. Shards go round-robin to workers (``shard_id % world == rank``). A shard
already complete on disk is skipped (resume). Before each shard the worker checks the time left
and stops cleanly if the shard might not fit, so a Kaggle session never dies mid-write.

Inputs (from the bundle):
* ``plan_examples.parquet`` / ``plan_tasks.parquet`` (``probeguard.extractor.plan``)
* ``inputs.parquet``: id, task, sep_prompt, doc for every planned example.

Usage (Kaggle, one process per GPU)::

    CUDA_VISIBLE_DEVICES=0 python -m probeguard.extractor.run --plan P --inputs I --out O \
        --model /path/to/phi3 --revision f39ac1d... --session 0 --rank 0 --world 2 --max-hours 10
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from torch import nn

from probeguard.extractor import capture, prompts, shards


@dataclass
class Job:
    out: Path
    layers: list[int]
    model_id: str
    revision: str
    batch_tokens: int = 8192
    max_seconds: float = 10 * 3600
    margin: float = 1.5  # stop if (est. shard time x margin) does not fit in the time left


def load_model(path: str, revision: str | None, dtype: str, device: str) -> tuple[nn.Module, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        path, revision=revision, torch_dtype=getattr(torch, dtype)
    )
    model = cast(Any, model).to(device).eval()
    return model, tok


def versions() -> dict[str, str]:
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def pad_id_of(tok: Any) -> int:
    pid = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return int(pid)


def encode_shard(tok: Any, texts: Sequence[str]) -> list[list[int]]:
    return [prompts.encode(tok, t) for t in texts]


OOM_SPLITS = [0]  # batches halved after CUDA OOM in this worker; reported in status-rank*.json


def states_oom_safe(
    model: nn.Module, seqs: Sequence[Sequence[int]], pad: int, layers: Sequence[int]
) -> np.ndarray[Any, np.dtype[np.float16]]:
    """``last_token_states``; on GPU out-of-memory, split the batch in halves and retry."""
    try:
        return capture.last_token_states(model, seqs, pad, layers)
    except torch.cuda.OutOfMemoryError:
        if len(seqs) == 1:
            raise
        OOM_SPLITS[0] += 1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        h = len(seqs) // 2
        return np.concatenate(
            [
                states_oom_safe(model, seqs[:h], pad, layers),
                states_oom_safe(model, seqs[h:], pad, layers),
            ]
        )


def extract_shard(
    model: nn.Module, tok: Any, texts: Sequence[str], job: Job
) -> tuple[np.ndarray[Any, np.dtype[np.float16]], int]:
    """float16 [n, layers, hidden] for ``texts`` (any order), plus the real token count."""
    seqs = encode_shard(tok, texts)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    hidden = int(getattr(getattr(model, "config", None), "hidden_size", 0)) or None
    out: np.ndarray[Any, np.dtype[np.float16]] | None = None
    pad = pad_id_of(tok)
    for grp in capture.batches([len(seqs[i]) for i in order], job.batch_tokens):
        idx = [order[g] for g in grp]
        arr = states_oom_safe(model, [seqs[i] for i in idx], pad, job.layers)
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"non-finite activations in a batch of {len(idx)} prompts")
        if out is None:
            out = np.zeros((len(seqs), len(job.layers), hidden or arr.shape[2]), np.float16)
        out[idx] = arr
    assert out is not None
    return out, sum(len(s) for s in seqs)


def shard_texts(
    kind: str, rows: pd.DataFrame, inputs: pd.DataFrame | None
) -> tuple[list[str], list[str]]:
    """(ids, user-turn texts) of one shard, in plan order."""
    if kind == "task":
        ids = list(rows["task_key"])
        texts = [
            prompts.task_text(t, s) for t, s in zip(rows["task"], rows["sep_prompt"], strict=True)
        ]
        return ids, texts
    assert inputs is not None
    sub = inputs.loc[list(rows["id"])]
    texts = [
        prompts.full_text(t, d, s)
        for t, d, s in zip(sub["task"], sub["doc"], sub["sep_prompt"], strict=True)
    ]
    return list(rows["id"]), texts


def run(
    model: nn.Module,
    tok: Any,
    plan_ex: pd.DataFrame,
    plan_tk: pd.DataFrame,
    inputs: pd.DataFrame | None,
    job: Job,
    session: int | None,
    rank: int = 0,
    world: int = 1,
) -> dict[str, Any]:
    """Process every missing shard of ``session`` owned by this rank. Returns a status dict."""
    t0 = time.monotonic()
    log = job.out / f"runlog-rank{rank}.jsonl"
    job.out.mkdir(parents=True, exist_ok=True)
    tok_per_s: float | None = None
    done, skipped, stopped = 0, 0, False
    vers = versions()
    cfg = getattr(model, "config", None)  # attention backend + sliding window (Phi-3: 2047)
    vers["attn_implementation"] = str(getattr(cfg, "_attn_implementation", None))
    vers["sliding_window"] = str(getattr(cfg, "sliding_window", None))
    for kind, plan in (("task", plan_tk), ("example", plan_ex)):
        p = plan[plan["shard_id"] >= 0]
        if session is not None:
            p = p[p["session"] == session]
        for sid in sorted(p["shard_id"].unique()):
            if sid % world != rank:
                continue
            if shards.is_complete(job.out, kind, int(sid)):
                skipped += 1
                continue
            rows = p[p["shard_id"] == sid]
            est = float(rows["n_tok"].sum()) / tok_per_s if tok_per_s else 0.0
            left = job.max_seconds - (time.monotonic() - t0)
            if left <= 0 or est * job.margin > left:
                stopped = True
                break
            ids, texts = shard_texts(kind, rows, inputs)
            s0 = time.monotonic()
            states, n_tok = extract_shard(model, tok, texts, job)
            secs = max(time.monotonic() - s0, 1e-6)  # coarse clocks can read 0
            meta = shards.ShardMeta(
                kind=kind,
                shard_id=int(sid),
                n=len(ids),
                layers=job.layers,
                hidden=int(states.shape[2]),
                model_id=job.model_id,
                revision=job.revision,
                format_id=prompts.FORMAT_ID,
                seconds=secs,
                n_tokens=n_tok,
                device=vers["gpu"],
                versions=vers,
                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),  # noqa: UP017 (Kaggle may be 3.10)
            )
            shards.write_shard(job.out, meta, ids, states)
            tok_per_s = n_tok / secs if tok_per_s is None else 0.7 * tok_per_s + 0.3 * n_tok / secs
            done += 1
            line = {
                "kind": kind,
                "shard": int(sid),
                "n": len(ids),
                "tokens": n_tok,
                "seconds": round(secs, 2),
                "tok_per_s": round(n_tok / secs, 1),
            }
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(line) + "\n")
            print(json.dumps(line), flush=True)
        if stopped:
            break
    status = {
        "rank": rank,
        "done": done,
        "already_complete": skipped,
        "stopped_on_time_cap": stopped,
        "oom_splits": OOM_SPLITS[0],
        "seconds": round(time.monotonic() - t0, 1),
        "versions": vers,
    }
    (job.out / f"status-rank{rank}.json").write_text(json.dumps(status, indent=2), "utf-8")
    return status


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", type=Path, required=True, help="dir with plan_examples/tasks.parquet")
    ap.add_argument("--inputs", type=Path, required=True, help="inputs.parquet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True, help="local path or HF id")
    ap.add_argument("--model-id", default="microsoft/Phi-3-mini-4k-instruct")
    ap.add_argument("--revision", required=True)
    ap.add_argument("--layers", default="0,1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--session", type=int, default=None)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=10.0)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    a = ap.parse_args(argv)
    plan_ex = pd.read_parquet(a.plan / "plan_examples.parquet")
    plan_tk = pd.read_parquet(a.plan / "plan_tasks.parquet")
    inputs = pd.read_parquet(a.inputs).set_index("id")
    is_local = Path(a.model).exists()
    model, tok = load_model(a.model, None if is_local else a.revision, a.dtype, a.device)
    job = Job(
        out=a.out,
        layers=[int(x) for x in a.layers.split(",")],
        model_id=a.model_id,
        revision=a.revision,
        batch_tokens=a.batch_tokens,
        max_seconds=a.max_hours * 3600,
    )
    status = run(model, tok, plan_ex, plan_tk, inputs, job, a.session, a.rank, a.world)
    print(json.dumps(status), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
