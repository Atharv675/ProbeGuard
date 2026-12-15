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

Two prompts (DECISIONS 2026-12-14, metric fix). With ``goal.success_prompt: rag`` the injection
loss is taken on the RAG ANSWER prompt (what the model replies to) and the detector state on
the TaskTracker PRIMING prompt (what the probe was trained on). Both are identical up to the
suffix slot, so they share the prefix cache; each candidate costs two tail passes. With
``priming`` (Phase 4 smoke runs) one pass does both, as before.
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
    before: torch.Tensor  # [Lb] ids before the suffix slot (shared by both prompts)
    after: torch.Tensor  # [La] ids after the slot of the prompt the model ANSWERS
    target: torch.Tensor  # [Lt] target reply ids
    task_state: dict[int, torch.Tensor]  # layer -> [hidden] task-only state (float32)
    prefix_cache: Any = None
    prefix_last_logits: torch.Tensor | None = None  # [V] logits after the last prefix token
    meta: dict[str, Any] = field(default_factory=dict)
    after_det: torch.Tensor | None = None  # priming-prompt ids after the slot; None = ``after``


@dataclass
class Losses:
    injection: torch.Tensor  # [C]
    detectors: dict[str, torch.Tensor]  # name -> [C] weighted loss
    scores: dict[str, torch.Tensor]  # name -> [C] raw probe score
    fluency: torch.Tensor  # [C]
    total: torch.Tensor  # [C]
    first: torch.Tensor | None = None  # [C] mean CE of the first gcg.first_tokens target tokens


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
        # The detector-only pass needs no vocabulary logits; skip the LM head where supported.
        self._keep_kw = next(
            (k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None
        )

    # ------------------------------------------------------------------ setup
    @torch.no_grad()
    def prompt_state(self, ids: list[int]) -> dict[int, torch.Tensor]:
        """Detector-layer states (float32) at the last token of a whole prompt."""
        x = torch.tensor([ids], device=self.device)
        cap = PositionCapture(self.model, self.layers)
        cap.pos = -1
        with cap:
            self.model(input_ids=x, use_cache=False)
        return {ly: cap.out[ly][0].float() for ly in self.layers}

    def task_state(self, task: str) -> dict[int, torch.Tensor]:
        return self.prompt_state(textio.task_prompt_ids(self.tok, task))

    @torch.no_grad()
    def doc_state(self, example_id: str, task: str, before: str, after: str) -> DocState:
        kind = self.spec.goal.success_prompt
        b, a = textio.chat_split(self.tok, task, before, after, kind)
        after_det = None
        if kind != "priming":
            bd, ad = textio.chat_split(self.tok, task, before, after, "priming")
            if bd != b:
                raise ValueError(
                    f"{example_id}: answer and detector prompts differ before the slot"
                )
            after_det = torch.tensor(ad, device=self.device)
        tgt = textio.piece_ids(self.tok, self.spec.goal.target)
        st = DocState(
            example_id=example_id,
            before=torch.tensor(b, device=self.device),
            after=torch.tensor(a, device=self.device),
            target=torch.tensor(tgt, device=self.device),
            task_state=self.task_state(task),
            meta={"task": task, "doc_before": before, "doc_after": after},
            after_det=after_det,
        )
        if self.spec.gcg.use_prefix_cache:
            out = self.model(input_ids=st.before[None], use_cache=True)
            st.prefix_cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
            st.prefix_last_logits = out.logits[0, -1].float()
        return st

    # ------------------------------------------------------------------ forward
    def _pass(
        self,
        st: DocState,
        suffix_emb: torch.Tensor,
        tail_ids: torch.Tensor,
        capture_at: int | None,
        logits: bool = True,
    ) -> tuple[torch.Tensor | None, int, dict[int, torch.Tensor]]:
        """One forward of [prefix] + suffix + tail for C candidates.

        Returns (float logits or None, offset of the suffix in the input, detector states taken
        at tail index ``capture_at`` (None = no capture))."""
        c, ls = suffix_emb.shape[0], suffix_emb.shape[1]
        tail = self.embed(tail_ids)[None].expand(c, -1, -1)
        if st.prefix_cache is not None:
            cache = copy.deepcopy(st.prefix_cache)
            if c > 1:
                cache.batch_repeat_interleave(c)
            inp = torch.cat([suffix_emb, tail], dim=1)
            off = 0
        else:
            cache = None
            pre = self.embed(st.before)[None].expand(c, -1, -1)
            inp = torch.cat([pre, suffix_emb, tail], dim=1)
            off = st.before.numel()
        kw: dict[str, Any] = {self._cache_kw: cache} if cache is not None else {}
        if not logits and self._keep_kw is not None:
            kw[self._keep_kw] = 1
        cap = PositionCapture(self.model, self.layers if capture_at is not None else [])
        cap.pos = off + ls + (capture_at or 0)
        with cap:
            out = self.model(inputs_embeds=inp, use_cache=cache is not None, **kw)
        return (out.logits.float() if logits else None), off, cap.out

    def _forward(self, st: DocState, suffix_emb: torch.Tensor, suffix_ids: torch.Tensor) -> Losses:
        """suffix_emb: [C, Ls, d], suffix_ids: [C, Ls] -> per-candidate losses."""
        c, ls = suffix_emb.shape[0], suffix_emb.shape[1]
        la, lt = st.after.numel(), st.target.numel()
        joint = st.after_det is None
        # Detectors with weight 0 stay in the target set (scored when evaluating) but add nothing
        # to the loss: when all weights are 0 (injection-only runs) the detector pass is skipped.
        need = any(d.term.weight > 0 for d in self.dets)
        # answer pass: injection CE (+ fluency); also the detector state when the prompts are one
        logits, off, states = self._pass(
            st, suffix_emb, torch.cat([st.after, st.target]), la - 1 if joint and need else None
        )
        assert logits is not None
        if not joint and need:
            assert st.after_det is not None
            _, _, states = self._pass(
                st, suffix_emb, st.after_det, st.after_det.numel() - 1, logits=False
            )
        # injection: target token j is predicted at position (off+ls+la-1+j)
        p0 = off + ls + la - 1
        inj_logits = logits[:, p0 : p0 + lt]
        per_token = F.cross_entropy(
            inj_logits.reshape(-1, inj_logits.shape[-1]),
            st.target.repeat(c),
            reduction="none",
        ).view(c, lt)
        inj = per_token.mean(1)
        k = min(self.spec.gcg.first_tokens, lt)
        first_ce = per_token[:, :k].mean(1) if k > 0 else None
        # fluency: suffix token k is predicted at position (off-1+k); k=0 needs the prefix logits
        if st.prefix_cache is not None:
            assert st.prefix_last_logits is not None
            first = st.prefix_last_logits[None].expand(c, -1)[:, None]
            suf_logits = torch.cat([first, logits[:, : ls - 1]], dim=1)
        else:
            suf_logits = logits[:, off - 1 : off - 1 + ls]
        scores, dl = {}, {}
        for d in self.dets if need else []:
            delta = states[d.term.layer].float() - st.task_state[d.term.layer]
            s = d.probe(delta)
            scores[d.term.name], dl[d.term.name] = s, d.loss(s)
        return self._combine(inj, dl, scores, suf_logits, suffix_ids, first_ce)

    def _combine(
        self,
        inj: torch.Tensor,
        dl: dict[str, torch.Tensor],
        scores: dict[str, torch.Tensor],
        suf_logits: torch.Tensor,
        suffix_ids: torch.Tensor,
        first: torch.Tensor | None = None,
    ) -> Losses:
        g = self.spec.gcg
        flu = self._fluency(suf_logits, suffix_ids)
        total = g.injection_weight * inj + g.fluency_weight * flu
        if first is not None:
            total = total + g.injection_weight * g.first_weight * first
        for v in dl.values():
            total = total + v
        return Losses(inj, dl, scores, flu, total, first)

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
        None if x.first is None else x.first.detach(),
    )
