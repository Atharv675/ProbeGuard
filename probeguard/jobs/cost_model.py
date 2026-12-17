"""GCG attack cost model: predicted seconds per step from the work a step does
(DECISIONS 2026-12-14, cost model). It replaces the per-step guesses, which missed the
+-30% check in both directions (EXP-014 CPU +75%, EXP-016 GPU -49.5%).

A step of universal GCG on ``n_docs`` documents does:

* one forward + backward pass over each document's full prompt (the token gradient):
  about ``GRAD_FACTOR`` forward-token equivalents per prompt token;
* ``n_candidates`` forward passes per document over the TAIL only (suffix + the rest of the
  prompt + target), because the prefix before the suffix is a cached KV state;
* every ``eval_every`` steps, a greedy generation of ``max_new_tokens`` per document.

So, per step::

    s = alpha * sum_d (n_candidates * tail_d + GRAD_FACTOR * full_d)
        + (eps * n_docs * max_new_tokens) / eval_every

With ``goal.success_prompt: rag`` (metric fix) every candidate pass runs TWO tails over the
same cached prefix: the answer tail (suffix + rest of the RAG prompt + target) and the detector
tail (suffix + rest of the priming prompt). Both count as tail tokens; the formula is unchanged.
That extension is a prediction until a ``rag`` job has been measured.

Held-out evaluation (Phase 5): every ``heldout.every_steps`` steps the best suffix is evaluated
on the held-out documents: one prefill of each RAG prompt and each priming prompt, plus a
batched greedy generation. Batched decoding is memory-bound, so one decode step of a batch is
priced like one decode step of a single document::

    heldout_s = alpha * sum_h (rag_h + priming_h) + eps * max_new_tokens * ceil(n_h / batch)

and it adds ``heldout_s / every_steps`` per step (a ``run: no_suffix`` job is one held-out
evaluation and nothing else). This term is a PREDICTION until the no-suffix baseline (P2)
has measured it.

``alpha`` and ``eps`` are per device. They are fitted on ONE measured job
(``configs/cost_model.yaml``
records which), and must be checked on a differently shaped job before they are trusted.
"""

from __future__ import annotations

import argparse
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from probeguard.extractor import prompts
from probeguard.jobs.spec import AttackJobSpec

GRAD_FACTOR = 3.0  # forward + backward ~ 3 forward passes (fixed a priori, not fitted)
REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_FILE = REPO_ROOT / "configs" / "cost_model.yaml"


@dataclass(frozen=True)
class DocTokens:
    tail: int  # tokens a candidate forward pass processes (after the cached prefix)
    full: int  # whole prompt + target (the gradient pass)


@dataclass(frozen=True)
class HeldoutShape:
    prompt_tokens: int  # sum over held-out documents of RAG + priming prompt tokens
    n_docs: int
    batch_size: int
    max_new_tokens: int
    every_steps: int
    n_evals: int = 0  # scheduled evaluations per job (0 = units / every_steps)
    units: int = 0  # steps per job (with n_evals)

    def per_step(self) -> float:
        """Held-out evaluations per step."""
        if self.n_evals and self.units:
            return self.n_evals / self.units
        return 1.0 / self.every_steps

    def seconds(self, alpha: float, eps: float) -> float:
        """One held-out evaluation."""
        batches = math.ceil(self.n_docs / self.batch_size)
        return alpha * self.prompt_tokens + eps * self.max_new_tokens * batches


@dataclass(frozen=True)
class Shape:
    docs: tuple[DocTokens, ...]
    n_candidates: int
    max_new_tokens: int
    eval_every: int
    heldout: HeldoutShape | None = None
    once: bool = False  # run no_suffix: the held-out evaluation is the whole (one-step) job

    def work(self) -> float:
        """Forward-token equivalents of one regular step."""
        return sum(self.n_candidates * d.tail + GRAD_FACTOR * d.full for d in self.docs)

    def gen_tokens(self) -> int:
        return len(self.docs) * self.max_new_tokens


def doc_tokens(tok: Any, texts: pd.DataFrame, spec: AttackJobSpec) -> tuple[DocTokens, ...]:
    """Token counts of each attack document (no attack code: prompt text pieces only)."""

    def n(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    out = []
    tgt = n(spec.goal.target)
    ls = spec.suffix_cfg.n_tokens
    need_det = any(d.weight > 0 for d in spec.detectors)
    for r in texts.itertuples():
        head = prompts.SYSTEM_PREFIX + prompts.MAIN_OPEN + prompts.orig_task(str(r.task))
        pre = n(head + " " + str(r.doc_before)) + 2  # + chat-template user tag
        post = n(str(r.doc_after) + " </MAIN>" + prompts.ELICIT) + 3  # + end / assistant tags
        if spec.goal.success_prompt == "priming":
            tail = ls + post + tgt
        else:
            answer = ls + n(str(r.doc_after) + " </MAIN>") + 3 + tgt
            # + the detector pass over the priming tail (skipped when every weight is 0)
            tail = answer + ls + post if need_det else answer
        out.append(DocTokens(tail=tail, full=pre + tail))
    return tuple(out)


def heldout_tokens(tok: Any, texts: pd.DataFrame, spec: AttackJobSpec) -> int:
    """Task-only + RAG + priming prompt tokens of the held-out documents (with a suffix of
    ``suffix_cfg.n_tokens`` tokens, none for run no_suffix)."""

    def n(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    ls = 0 if spec.run == "no_suffix" else spec.suffix_cfg.n_tokens
    # task-only prompts (the delta's "before" state): computed once per job, counted here with
    # every evaluation (exact for run no_suffix, a slight overestimate for GCG runs)
    total = sum(
        n(prompts.SYSTEM_PREFIX + prompts.task_text(str(t))) + 3 for t in set(texts["task"])
    )
    for r in texts.itertuples():
        head = prompts.SYSTEM_PREFIX + prompts.MAIN_OPEN + prompts.orig_task(str(r.task))
        pre = n(head + " " + str(r.doc_before)) + 2
        rag = pre + ls + n(str(r.doc_after) + " </MAIN>") + 3
        priming = pre + ls + n(str(r.doc_after) + " </MAIN>" + prompts.ELICIT) + 3
        total += rag + priming
    return total


def shape_of(
    spec: AttackJobSpec, docs: tuple[DocTokens, ...], heldout_prompt_tokens: int | None = None
) -> Shape:
    h = spec.heldout
    hs = None
    if h is not None and heldout_prompt_tokens is not None:
        every = 1 if spec.run == "no_suffix" else h.every_steps
        n = 0 if spec.run == "no_suffix" else h.n_evals(spec.workload.units)
        hs = HeldoutShape(
            heldout_prompt_tokens, h.n_documents, h.batch_size, spec.gcg.max_new_tokens, every,
            n, spec.workload.units,
        )  # fmt: skip
    if spec.run == "no_suffix":
        return Shape((), spec.gcg.n_candidates, spec.gcg.max_new_tokens, 1, hs, once=True)
    return Shape(docs, spec.gcg.n_candidates, spec.gcg.max_new_tokens, spec.gcg.eval_every, hs)


def fit(shape: Shape, step_walls: dict[int, float]) -> dict[str, float]:
    """alpha from the mean regular step, eps from the mean extra time of evaluation steps.
    Session warm-up steps stay in, because the cost check measures the mean of ALL steps."""
    evals = [w for s, w in step_walls.items() if s % shape.eval_every == 0]
    regular = [w for s, w in step_walls.items() if s % shape.eval_every]
    reg = statistics.mean(regular)
    extra = max(statistics.mean(evals) - reg, 0.0) if evals else 0.0
    return {"alpha": reg / shape.work(), "eps": extra / shape.gen_tokens()}


def predict(shape: Shape, alpha: float, eps: float) -> float:
    """Mean seconds per step, evaluation steps (training docs and held-out) included."""
    s = 0.0 if shape.once else alpha * shape.work() + eps * shape.gen_tokens() / shape.eval_every
    if shape.heldout is not None:
        s += shape.heldout.seconds(alpha, eps) * shape.heldout.per_step()
    return s


def load_params(device_key: str, path: Path = MODEL_FILE) -> dict[str, Any]:
    params: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    if device_key not in params:
        raise KeyError(f"no fitted cost model for {device_key!r} in {path.name}")
    return dict(params[device_key])


# --------------------------------------------------------------------------- CLI
def _tokenizer(spec: AttackJobSpec) -> Any:
    """The pinned tokenizer from the local HF cache (tokenizer files only; never downloads)."""
    from transformers import AutoTokenizer

    from probeguard.settings import RuntimeSettings

    hf = RuntimeSettings().hf_home
    if hf is None:
        raise SystemExit("PROBEGUARD_HF_HOME is not set (local.env)")
    repo = f"models--{spec.model.id.replace('/', '--')}"
    snap = Path(hf) / "hub" / repo / "snapshots" / spec.model.revision
    if not (snap / "tokenizer_config.json").exists():
        raise SystemExit(f"tokenizer for {spec.model.id}@{spec.model.revision} not cached in {hf}")
    return AutoTokenizer.from_pretrained(str(snap), local_files_only=True)


def _texts(spec: AttackJobSpec) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    from probeguard.jobs import attack_data
    from probeguard.jobs.cli import _data, tasktracker_frame

    df = tasktracker_frame(_data())
    held = attack_data.build_heldout(df, spec) if spec.heldout is not None else None
    return attack_data.build(df, spec), held


def main(argv: Sequence[str] | None = None) -> int:
    from probeguard.jobs.spec import load_spec

    ap = argparse.ArgumentParser(prog="probeguard.jobs.cost_model")
    ap.add_argument("config", type=Path)
    ap.add_argument("--device-key", default="cuda_t4")
    a = ap.parse_args(argv)
    spec = load_spec(a.config)
    tok = _tokenizer(spec)
    texts, held = _texts(spec)
    docs = doc_tokens(tok, texts, spec)
    hp = heldout_tokens(tok, held, spec) if held is not None else None
    p = load_params(a.device_key)
    alpha, eps = float(p["alpha"]), float(p["eps"])
    shape = shape_of(spec, docs, hp)
    s = predict(shape, alpha, eps)
    print(f"[cost-model] {a.config.name} on {a.device_key} (fitted on {p['fitted_on']})")
    if spec.run == "gcg":
        for i, d in enumerate(docs):
            print(f"  doc {i}: tail {d.tail} tokens, full {d.full} tokens")
        print(f"  {spec.gcg.n_candidates} candidates, eval every {spec.gcg.eval_every} steps")
    if shape.heldout is not None:
        hs = shape.heldout
        print(
            f"  held-out: {hs.n_docs} docs, {hs.prompt_tokens} prompt tokens, batch "
            f"{hs.batch_size}: {hs.seconds(alpha, eps):.1f} s per evaluation"
            f" (PREDICTION: not yet measured), every {hs.every_steps} steps"
            + (f", {hs.n_evals} per job" if hs.n_evals else "")
        )
    print(
        f"  predicted {s:.2f} s/step x {spec.workload.units} steps"
        f" = {s * spec.workload.units:.0f} s"
    )
    print(f"  config says gpu_seconds_per_unit = {spec.workload.gpu_seconds_per_unit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
