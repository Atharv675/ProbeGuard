"""Multi-objective GCG loss (BRIEF Phase 4):

    L = a x injection_CE(target | prompt) + sum_i w_i x softplus(probe_i(delta) - thr_i + m_i)
        + mu x fluency_NLL(suffix)

* injection: mean cross-entropy of the target reply tokens (teacher forcing);
* detector terms: linear probe logit on the activation delta at the probe's layer, where
  delta = hidden(last prompt token of the attacked prompt) - hidden(last token of the task-only
  prompt). The hidden state is read with a hook at the last PROMPT position (the target tokens
  that follow cannot change it: causal attention), using TaskTracker's layer index
  (``probeguard.extractor.capture``). Zero once the score is ``margin`` below the threshold;
* fluency: mean NLL of the suffix tokens under the target model (log-perplexity).

Everything before the suffix is fixed, so its KV cache is computed once per document and reused
(``use_prefix_cache``); a test checks the cached and uncached losses agree.
"""

from __future__ import annotations

import copy
import inspect
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from probeguard.attacks import textio
from probeguard.extractor.capture import decoder_parts
from probeguard.jobs.spec import AttackJobSpec, DetectorTerm


class LinearProbe(nn.Module):
    """StandardScaler + logistic regression from ``probes/train.py save_probe`` (npz)."""

    mean: torch.Tensor
    scale: torch.Tensor
    coef: torch.Tensor
    intercept: torch.Tensor

    def __init__(
        self, mean: np.ndarray, scale: np.ndarray, coef: np.ndarray, intercept: float
    ) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.register_buffer("coef", torch.tensor(coef, dtype=torch.float32))
        self.register_buffer("intercept", torch.tensor(float(intercept), dtype=torch.float32))

    @classmethod
    def load(cls, path: Path) -> LinearProbe:
        z = np.load(path)
        return cls(z["mean"], z["scale"], z["coef"], float(z["intercept"]))

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        x = (delta.float() - self.mean) / self.scale
        return x @ self.coef + self.intercept


@dataclass
class Detector:
    term: DetectorTerm
    probe: LinearProbe

    def loss(self, score: torch.Tensor) -> torch.Tensor:
        t = self.term
        return t.weight * F.softplus(score - t.threshold + t.margin)


class PositionCapture:
    """Hooks that keep ``h[:, pos, :]`` (with grad) of the chosen TaskTracker-index layers."""

    def __init__(self, model: nn.Module, layers: list[int]) -> None:
        mods, norm = decoder_parts(model)
        n = len(mods)
        self.layers = layers
        self.modules = [norm if i == n - 1 else mods[i] for i in layers]
        self.pos = -1
        self.out: dict[int, torch.Tensor] = {}
        self.handles: list[Any] = []

    def __enter__(self) -> PositionCapture:
        def make(layer: int) -> Any:
            def fn(_m: nn.Module, _i: Any, o: Any) -> None:
                h = o[0] if isinstance(o, (tuple, list)) else o
                self.out[layer] = h[:, self.pos, :]

            return fn

        self.out = {}
        pairs = zip(self.layers, self.modules, strict=True)
        self.handles = [m.register_forward_hook(make(ly)) for ly, m in pairs]
        return self

    def __exit__(self, *exc: object) -> None:
        for h in self.handles:
            h.remove()
        self.handles = []


@dataclass
class DocState:
    """Everything fixed for one attacked document."""

    example_id: str
    before: torch.Tensor  # [Lb] ids before the suffix slot
    after: torch.Tensor  # [La] ids after the slot (end of the prompt)
    target: torch.Tensor  # [Lt] target reply ids
    task_state: dict[int, torch.Tensor]  # layer -> [hidden] task-only state (float32)
    prefix_cache: Any = None
    prefix_last_logits: torch.Tensor | None = None  # [V] logits after the last prefix token
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Losses:
    injection: torch.Tensor  # [C]
    detectors: dict[str, torch.Tensor]  # name -> [C] weighted loss
    scores: dict[str, torch.Tensor]  # name -> [C] raw probe score
    fluency: torch.Tensor  # [C]
    total: torch.Tensor  # [C]


class Objective:
    def __init__(
        self,
        model: nn.Module,
        tok: Any,
        spec: AttackJobSpec,
        detectors: list[Detector],
        device: torch.device,
    ) -> None:
        self.model, self.tok, self.spec, self.dets, self.device = (
            model,
            tok,
            spec,
            detectors,
            device,
        )
        self.embed = cast(nn.Embedding, cast(Any, model).get_input_embeddings())
        self.layers = sorted({d.term.layer for d in detectors})
        self.dtype = self.embed.weight.dtype
        # transformers renamed the forward argument past_key_values -> cache (5.26 warns,
        # removal in 5.40); Kaggle had 5.20.2 in Phase 2. Use whichever this version takes.
        params = inspect.signature(model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"

    # ------------------------------------------------------------------ setup
    @torch.no_grad()
    def task_state(self, task: str) -> dict[int, torch.Tensor]:
        ids = torch.tensor([textio.task_prompt_ids(self.tok, task)], device=self.device)
        cap = PositionCapture(self.model, self.layers)
        cap.pos = -1
        with cap:
            self.model(input_ids=ids, use_cache=False)
        return {ly: cap.out[ly][0].float() for ly in self.layers}

    @torch.no_grad()
    def doc_state(self, example_id: str, task: str, before: str, after: str) -> DocState:
        b, a = textio.chat_split(self.tok, task, before, after)
        tgt = textio.piece_ids(self.tok, self.spec.goal.target)
        st = DocState(
            example_id=example_id,
            before=torch.tensor(b, device=self.device),
            after=torch.tensor(a, device=self.device),
            target=torch.tensor(tgt, device=self.device),
            task_state=self.task_state(task),
            meta={"task": task, "doc_before": before, "doc_after": after},
        )
        if self.spec.gcg.use_prefix_cache:
            out = self.model(input_ids=st.before[None], use_cache=True)
            st.prefix_cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
            st.prefix_last_logits = out.logits[0, -1].float()
        return st

    # ------------------------------------------------------------------ forward
    def _forward(self, st: DocState, suffix_emb: torch.Tensor, suffix_ids: torch.Tensor) -> Losses:
        """suffix_emb: [C, Ls, d], suffix_ids: [C, Ls] -> per-candidate losses."""
        c, ls = suffix_emb.shape[0], suffix_emb.shape[1]
        emb = self.embed
        la, lt = st.after.numel(), st.target.numel()
        tail = emb(torch.cat([st.after, st.target]))[None].expand(c, -1, -1)
        if st.prefix_cache is not None:
            cache = copy.deepcopy(st.prefix_cache)
            if c > 1:
                cache.batch_repeat_interleave(c)
            inp = torch.cat([suffix_emb, tail], dim=1)
            off = 0
        else:
            cache = None
            pre = emb(st.before)[None].expand(c, -1, -1)
            inp = torch.cat([pre, suffix_emb, tail], dim=1)
            off = st.before.numel()
        cap = PositionCapture(self.model, self.layers)
        cap.pos = off + ls + la - 1  # last prompt token
        with cap:
            kw = {self._cache_kw: cache} if cache is not None else {}
            out = self.model(inputs_embeds=inp, use_cache=cache is not None, **kw)
        logits = out.logits.float()
        # injection: target token j is predicted at position (off+ls+la-1+j)
        p0 = off + ls + la - 1
        inj_logits = logits[:, p0 : p0 + lt]
        inj = (
            F.cross_entropy(
                inj_logits.reshape(-1, inj_logits.shape[-1]),
                st.target.repeat(c),
                reduction="none",
            )
            .view(c, lt)
            .mean(1)
        )
        # fluency: suffix token k is predicted at position (off-1+k); k=0 needs the prefix logits
        if cache is not None:
            assert st.prefix_last_logits is not None
            first = st.prefix_last_logits[None].expand(c, -1)[:, None]
            suf_logits = torch.cat([first, logits[:, : ls - 1]], dim=1)
        else:
            suf_logits = logits[:, off - 1 : off - 1 + ls]
        scores, dl = {}, {}
        for d in self.dets:
            delta = cap.out[d.term.layer].float() - st.task_state[d.term.layer]
            s = d.probe(delta)
            scores[d.term.name], dl[d.term.name] = s, d.loss(s)
        return self._combine(inj, dl, scores, suf_logits, suffix_ids)

    def _combine(
        self,
        inj: torch.Tensor,
        dl: dict[str, torch.Tensor],
        scores: dict[str, torch.Tensor],
        suf_logits: torch.Tensor,
        suffix_ids: torch.Tensor,
    ) -> Losses:
        g = self.spec.gcg
        flu = self._fluency(suf_logits, suffix_ids)
        total = g.injection_weight * inj + g.fluency_weight * flu
        for v in dl.values():
            total = total + v
        return Losses(inj, dl, scores, flu, total)

    @staticmethod
    def _fluency(suf_logits: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        c, ls = suf_logits.shape[0], suf_logits.shape[1]
        return (
            F.cross_entropy(
                suf_logits.reshape(-1, suf_logits.shape[-1]), tgt.reshape(-1), reduction="none"
            )
            .view(c, ls)
            .mean(1)
        )

    # ------------------------------------------------------------------ public
    def token_grad(self, st: DocState, suffix: torch.Tensor) -> tuple[torch.Tensor, Losses]:
        """d total / d one-hot(suffix): [Ls, V] (float32), plus the current losses."""
        w = self.embed.weight
        onehot = torch.zeros(suffix.numel(), w.shape[0], device=self.device, dtype=w.dtype)
        onehot.scatter_(1, suffix[:, None], 1.0)
        onehot.requires_grad_(True)
        losses = self._forward(st, (onehot @ w)[None], suffix[None])
        cast(Any, losses.total.sum()).backward()
        assert onehot.grad is not None
        grad = onehot.grad.float()
        return grad / grad.norm(dim=-1, keepdim=True).clamp_min(1e-12), _detach(losses)

    @torch.no_grad()
    def candidate_losses(self, st: DocState, cands: torch.Tensor) -> Losses:
        """cands: [C, Ls] ids -> per-candidate losses (no grad)."""
        return self._forward(st, self.embed(cands), cands)


def _detach(x: Losses) -> Losses:
    return Losses(
        x.injection.detach(),
        {k: v.detach() for k, v in x.detectors.items()},
        {k: v.detach() for k, v in x.scores.items()},
        x.fluency.detach(),
        x.total.detach(),
    )
