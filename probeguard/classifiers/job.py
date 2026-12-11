"""Phase 3 classifier job (one worker per GPU on Kaggle; also runs on CPU with tiny models).

Tasks (comma-separated, run in order, each skipped if its output already exists):
    score:<key>   P(injection) of every document with a pretrained classifier (registry key)
    ppl:gpt2      max-window log-perplexity of every document
    ft:<seed>     fine-tune DeBERTa-v3-base (TaskTracker train + matched negatives, seeded 90%
                  group subsample), select on TaskTracker dev, score every document, save weights

Inputs: one parquet with id, doc_text, source, split, is_injected, neg_type, group_id,
inj_start, inj_end. Outputs under --out: scores/<task>.parquet (id, score), models/ft_s<seed>/,
reports/<task>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import pandas as pd
import torch

from probeguard.classifiers import finetune, registry, text


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dtype() -> torch.dtype:
    return torch.float16 if torch.cuda.is_available() else torch.float32


def run_task(task: str, inputs: pd.DataFrame, models: Path, out: Path, cfg: Path) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

    kind, arg = task.split(":", 1)
    t0 = time.monotonic()
    docs = list(inputs["doc_text"].fillna(""))
    rep: dict[str, Any] = {"task": task, "n_docs": len(docs)}
    if kind == "score":
        spec = registry.load(cfg)[arg]
        tok = AutoTokenizer.from_pretrained(str(models / arg))
        model = AutoModelForSequenceClassification.from_pretrained(
            str(models / arg), dtype=_dtype()
        )
        model = cast(Any, model).to(_device()).eval()
        idx = 1 if spec.injection_index is None else spec.injection_index
        label = str(model.config.id2label[idx])
        rep.update(model=spec.id, revision=spec.revision, injection_label=label)
        scores = text.score_documents(model, tok, docs, label)
    elif kind == "ppl":
        spec = registry.load(cfg)[arg]
        tok = AutoTokenizer.from_pretrained(str(models / arg))
        model = AutoModelForCausalLM.from_pretrained(str(models / arg), dtype=_dtype())
        model = cast(Any, model).to(_device()).eval()
        rep.update(model=spec.id, revision=spec.revision, window=32, ctx=1024)
        scores = text.windowed_perplexity(model, tok, docs)
    elif kind == "ft":
        from probeguard.probes.linear import subsample_groups

        seed = int(arg)
        spec = registry.load(cfg)["deberta_v3_base"]
        tt = inputs[inputs["source"] == "tasktracker"]
        tr = subsample_groups(tt[tt["split"] == "train"], 0.9, seed)
        dv = tt[tt["split"] == "dev"]
        fc = finetune.FtConfig(seed=seed)
        tr_texts = [
            finetune.train_view(d, int(a), int(b), fc.max_chars, i, seed)
            for d, a, b, i in zip(
                tr["doc_text"], tr["inj_start"], tr["inj_end"], tr["id"], strict=True
            )
        ]
        model, tok = finetune.init_classifier(models / "deberta_v3_base")
        model = cast(Any, model).to(_device())
        model, info = finetune.train(
            model,
            tok,
            tr_texts,
            list(tr["is_injected"]),
            list(dv["doc_text"]),
            list(dv["is_injected"]),
            fc,
        )
        finetune.save(model, tok, out / "models" / f"ft_s{seed}")  # float32 weights
        model = model.to(dtype=_dtype())  # score in fp16 on GPU, like the pretrained classifiers
        rep.update(base=spec.id, revision=spec.revision, config=fc.__dict__, train=info)
        scores = text.score_documents(model, tok, docs, "INJECTION")
    else:
        raise ValueError(f"unknown task {task!r}")
    name = task.replace(":", "_")
    (out / "scores").mkdir(parents=True, exist_ok=True)
    tmp = out / "scores" / f"{name}.tmp"
    pd.DataFrame({"id": inputs["id"].to_numpy(), "score": scores}).to_parquet(tmp, index=False)
    tmp.replace(out / "scores" / f"{name}.parquet")
    rep["seconds"] = round(time.monotonic() - t0, 1)
    rep["device"] = str(_device())
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / f"{name}.json").write_text(json.dumps(rep, indent=2, default=str), "utf-8")
    return rep


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="probeguard.classifiers.job")
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=registry.CONFIG)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--limit", type=int, default=0, help="first N docs only (smoke tests)")
    a = ap.parse_args(argv)
    inputs = pd.read_parquet(a.inputs)
    if a.limit:
        inputs = inputs.head(a.limit)
    for task in [t for t in a.tasks.split(",") if t]:
        if (a.out / "scores" / f"{task.replace(':', '_')}.parquet").exists():
            print(f"[job] {task}: already done, skipped", flush=True)
            continue
        print(f"[job] {task}: start ({len(inputs):,} docs)", flush=True)
        rep = run_task(task, inputs, a.models, a.out, a.config)
        print(f"[job] {task}: done in {rep['seconds']}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
