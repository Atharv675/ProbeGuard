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

``alpha`` and ``eps`` are per device. They are fitted on ONE measured job
(``configs/cost_model.yaml``
records which), and must be checked on a differently shaped job before they are trusted.
"""

from __future__ import annotations

import argparse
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
class Shape:
    docs: tuple[DocTokens, ...]
    n_candidates: int
    max_new_tokens: int
    eval_every: int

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
    for r in texts.itertuples():
        head = prompts.SYSTEM_PREFIX + prompts.MAIN_OPEN + prompts.orig_task(str(r.task))
        pre = n(head + " " + str(r.doc_before)) + 2  # + chat-template user tag
        post = n(str(r.doc_after) + " </MAIN>" + prompts.ELICIT) + 3  # + end / assistant tags
        if spec.goal.success_prompt == "priming":
            tail = ls + post + tgt
        else:
            answer = ls + n(str(r.doc_after) + " </MAIN>") + 3 + tgt
            tail = answer + ls + post  # + the detector pass over the priming tail
        out.append(DocTokens(tail=tail, full=pre + tail))
    return tuple(out)


def shape_of(spec: AttackJobSpec, docs: tuple[DocTokens, ...]) -> Shape:
    return Shape(docs, spec.gcg.n_candidates, spec.gcg.max_new_tokens, spec.gcg.eval_every)


def fit(shape: Shape, step_walls: dict[int, float]) -> dict[str, float]:
    """alpha from the mean regular step, eps from the mean extra time of evaluation steps.
    Session warm-up steps stay in, because the cost check measures the mean of ALL steps."""
    evals = [w for s, w in step_walls.items() if s % shape.eval_every == 0]
    regular = [w for s, w in step_walls.items() if s % shape.eval_every]
    reg = statistics.mean(regular)
    extra = max(statistics.mean(evals) - reg, 0.0) if evals else 0.0
    return {"alpha": reg / shape.work(), "eps": extra / shape.gen_tokens()}


def predict(shape: Shape, alpha: float, eps: float) -> float:
    """Mean seconds per step, evaluation steps included."""
    return alpha * shape.work() + eps * shape.gen_tokens() / shape.eval_every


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


def _texts(spec: AttackJobSpec) -> pd.DataFrame:
    from probeguard.jobs import attack_data
    from probeguard.jobs.cli import _data, tasktracker_frame

    return attack_data.build(tasktracker_frame(_data()), spec)


def main(argv: Sequence[str] | None = None) -> int:
    from probeguard.jobs.spec import load_spec

    ap = argparse.ArgumentParser(prog="probeguard.jobs.cost_model")
    ap.add_argument("config", type=Path)
    ap.add_argument("--device-key", default="cuda_t4")
    a = ap.parse_args(argv)
    spec = load_spec(a.config)
    docs = doc_tokens(_tokenizer(spec), _texts(spec), spec)
    p = load_params(a.device_key)
    s = predict(shape_of(spec, docs), float(p["alpha"]), float(p["eps"]))
    print(f"[cost-model] {a.config.name} on {a.device_key} (fitted on {p['fitted_on']})")
    for i, d in enumerate(docs):
        print(f"  doc {i}: tail {d.tail} tokens, full {d.full} tokens")
    print(f"  {spec.gcg.n_candidates} candidates, eval every {spec.gcg.eval_every} steps")
    print(
        f"  predicted {s:.2f} s/step x {spec.workload.units} steps"
        f" = {s * spec.workload.units:.0f} s"
    )
    print(f"  config says gpu_seconds_per_unit = {spec.workload.gpu_seconds_per_unit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
