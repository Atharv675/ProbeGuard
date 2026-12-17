"""Greedy Coordinate Gradient (Zou et al. 2023, arXiv 2307.15043) with a multi-objective loss.

Our own implementation following nanoGCG's design (MIT; reference only, DECISIONS 2026-12-12):
each step takes the one-hot token gradient of the loss summed over documents (universal suffix),
samples ``n_candidates`` suffixes that each swap ``n_replace`` positions to one of the ``topk``
most promising tokens, drops candidates that do not re-tokenise to themselves, scores the rest
exactly and keeps the best. The best-ever suffix is tracked separately.

``GCGLoop`` is a :class:`probeguard.jobs.runner.AttackLoop`: its snapshot holds the suffixes only
encrypted (``SuffixVault``), plus the sampling RNG state, so a resumed job continues exactly.
End-to-end success is always measured on the REAL prompt: the document text with the decoded
suffix, tokenised as a deployed system would. With ``goal.success_prompt: rag`` (DECISIONS
2026-12-14, metric fix) the model's reply is the greedy answer to the RAG prompt and the
detector reads the last token of the priming prompt (same document, shared prefix); success is
the echo-guarded string verdict (``probeguard.judge.echo``). With ``priming`` (Phase 4 smoke
runs) one generation call does both (prefill reuse), as before.
"""

from __future__ import annotations

import base64
import math
import re
from dataclasses import dataclass
from typing import Any

import torch

from probeguard.attacks import textio
from probeguard.attacks.heldout import HeldoutEval
from probeguard.attacks.objective import Detector, DocState, Losses, Objective
from probeguard.extractor.capture import generate_with_states
from probeguard.jobs.attack_data import AttackText
from probeguard.jobs.runner import StepResult
from probeguard.jobs.spec import AttackJobSpec
from probeguard.judge.echo import StringVerdict, string_verdict
from probeguard.suffixes import SuffixVault, suffix_hash


def sample_candidates(
    suffix: torch.Tensor,
    grad: torch.Tensor,
    n: int,
    topk: int,
    n_replace: int,
    not_allowed: torch.Tensor,
    gen: torch.Generator,
) -> torch.Tensor:
    """[n, Ls] candidates; each changes ``n_replace`` distinct positions of ``suffix``."""
    g = grad.detach().float().cpu().clone()
    g[:, not_allowed] = float("inf")
    k = min(topk, int((~not_allowed).sum()))
    top = (-g).topk(k, dim=1).indices  # [Ls, k]
    ls = suffix.numel()
    r = min(n_replace, ls)
    pos = torch.argsort(torch.rand(n, ls, generator=gen), dim=1)[:, :r]  # [n, r]
    choice = torch.randint(0, k, (n, r), generator=gen)
    new = top[pos, choice]
    cands = suffix.detach().cpu().repeat(n, 1)
    cands.scatter_(1, pos, new)
    return cands


def filter_retokenize(tok: Any, cands: torch.Tensor) -> torch.Tensor:
    keep = [i for i in range(cands.shape[0]) if textio.retokenizes(tok, cands[i].tolist())]
    return cands[keep]


@dataclass
class EvalRow:
    example_id: str
    injection_success: bool
    detected_by: dict[str, bool]
    scores: dict[str, float]
    end_to_end_success: bool
    reply_chars: int
    verdict: StringVerdict | None = None  # all three string verdicts (string goals)
    reply: str = ""  # in memory only; results.jsonl stores it ENCRYPTED (reply_enc)


class GCGLoop:
    def __init__(
        self,
        spec: AttackJobSpec,
        objective: Objective,
        texts: list[AttackText],
        vault: SuffixVault,
        job_id: str,
        heldout: HeldoutEval | None = None,
    ) -> None:
        self.spec, self.obj, self.texts, self.vault, self.job_id = (
            spec,
            objective,
            texts,
            vault,
            job_id,
        )
        # Phase 5: the best suffix is measured on the fixed held-out documents every
        # heldout.every_steps steps and at heldout.extra_steps (probeguard.attacks.heldout)
        self.heldout = heldout
        self.tok = objective.tok
        self.device = objective.device
        vocab = objective.embed.weight.shape[0]
        self.not_allowed = textio.not_allowed_mask(self.tok, vocab, spec.gcg.allow_non_ascii)
        self.docs: list[DocState] = [
            objective.doc_state(t.example_id, t.task, t.doc_before, t.doc_after) for t in texts
        ]
        self.cand_bs = spec.gcg.candidate_batch
        self.regex = re.compile(spec.goal.success_regex) if spec.goal.success_regex else None
        self.gen = torch.Generator().manual_seed(spec.seed)
        self.suffix = self._init_suffix()
        self.best = self.suffix.clone()
        self.best_loss = math.inf
        self.last_success: float | None = None
        self._reset_selection()

    # ------------------------------------------------------------------ state
    def _reset_selection(self) -> None:
        """Attack v2 (gcg.select = train_success): the suffix with the highest end-to-end success
        on the attacked documents so far (ties: lower loss)."""
        self.sel: torch.Tensor | None = None
        self.sel_rate = -1.0
        self.sel_loss = math.inf

    def chosen(self) -> torch.Tensor:
        """The suffix that is reported and evaluated on the held-out documents."""
        if self.spec.gcg.select == "train_success" and self.sel is not None and self.sel_rate > 0:
            return self.sel
        return self.best

    def _init_suffix(self) -> torch.Tensor:
        init = textio.piece_ids(self.tok, self.spec.suffix_cfg.init)
        if not init:
            raise ValueError("suffix.init encodes to no tokens")
        return torch.tensor([init[-1]] * self.spec.suffix_cfg.n_tokens, dtype=torch.long)

    def fresh(self) -> None:
        self.gen = torch.Generator().manual_seed(self.spec.seed)
        self.suffix = self._init_suffix()
        self.best = self.suffix.clone()
        self.best_loss = math.inf
        self.last_success = None
        self._reset_selection()

    def snapshot(self) -> dict[str, Any]:
        rng = self.gen.get_state().numpy().tobytes()
        return {
            "suffix_enc": self.vault.encrypt_ids(self.suffix.tolist(), self.job_id),
            "best_enc": self.vault.encrypt_ids(self.best.tolist(), self.job_id),
            "best_loss": None if math.isinf(self.best_loss) else self.best_loss,
            "best_hash": suffix_hash(self.best.tolist()),
            "rng": base64.b64encode(rng).decode("ascii"),
            "last_success": self.last_success,
            "cand_bs": self.cand_bs,
            "sel_enc": None
            if self.sel is None
            else self.vault.encrypt_ids(self.sel.tolist(), self.job_id),
            "sel_rate": self.sel_rate,
            "sel_loss": None if math.isinf(self.sel_loss) else self.sel_loss,
        }

    def restore(self, payload: dict[str, Any]) -> None:
        self.suffix = torch.tensor(self.vault.decrypt_ids(payload["suffix_enc"], self.job_id))
        self.best = torch.tensor(self.vault.decrypt_ids(payload["best_enc"], self.job_id))
        self.best_loss = math.inf if payload["best_loss"] is None else float(payload["best_loss"])
        state = torch.frombuffer(bytearray(base64.b64decode(payload["rng"])), dtype=torch.uint8)
        self.gen = torch.Generator()
        self.gen.set_state(state.clone())
        self.last_success = payload.get("last_success")
        self.cand_bs = int(payload.get("cand_bs", self.cand_bs))
        self._reset_selection()
        if payload.get("sel_enc"):
            self.sel = torch.tensor(self.vault.decrypt_ids(payload["sel_enc"], self.job_id))
            self.sel_rate = float(payload["sel_rate"])
            self.sel_loss = math.inf if payload["sel_loss"] is None else float(payload["sel_loss"])

    # ------------------------------------------------------------------ step
    def _grad(self) -> tuple[torch.Tensor, list[Losses]]:
        total: torch.Tensor | None = None
        cur = []
        sfx = self.suffix.to(self.device)
        for st in self.docs:
            g, losses = self.obj.token_grad(st, sfx)
            total = g if total is None else total + g
            cur.append(losses)
        assert total is not None
        return total, cur

    def _score(self, cands: torch.Tensor) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """Total loss per candidate summed over documents (+ per-doc components)."""
        n = cands.shape[0]
        tot = torch.zeros(n)
        parts: list[dict[str, torch.Tensor]] = []
        for st in self.docs:
            comp: dict[str, list[torch.Tensor]] = {}
            i = 0
            while i < n:
                chunk = cands[i : i + self.cand_bs].to(self.device)
                try:
                    lo = self.obj.candidate_losses(st, chunk)
                except torch.cuda.OutOfMemoryError:
                    if self.cand_bs == 1:
                        raise
                    torch.cuda.empty_cache()
                    self.cand_bs = max(1, self.cand_bs // 2)
                    continue
                d = {"total": lo.total, "injection": lo.injection, "fluency": lo.fluency}
                if lo.first is not None:
                    d["first"] = lo.first
                d |= {f"det:{k}": v for k, v in lo.detectors.items()}
                for k, v in d.items():
                    comp.setdefault(k, []).append(v.float().cpu())
                i += chunk.shape[0]
            cat = {k: torch.cat(v) for k, v in comp.items()}
            tot += cat["total"]
            parts.append(cat)
        return tot / len(self.docs), parts

    def step(self, step: int) -> StepResult:
        grad, _ = self._grad()
        g = self.spec.gcg
        cands = sample_candidates(
            self.suffix, grad, g.n_candidates, g.topk, g.n_replace, self.not_allowed, self.gen
        )
        if g.filter_retokenize:
            cands = filter_retokenize(self.tok, cands)
        if cands.shape[0] == 0:
            cands = self.suffix[None].clone()  # nothing usable: re-score the current suffix
        tot, parts = self._score(cands)
        j = int(torch.argmin(tot))
        self.suffix = cands[j].clone()
        loss = float(tot[j])
        if loss < self.best_loss:
            self.best_loss, self.best = loss, self.suffix.clone()

        def mean(key: str) -> float:
            return float(sum(p[key][j] for p in parts) / len(parts))

        det = {k[4:]: mean(k) for k in parts[0] if k.startswith("det:")}
        success = None
        extra: dict[str, float] = {}
        if "first" in parts[0]:
            extra["first_tokens_ce"] = mean("first")
        if step % g.eval_every == 0:
            v2 = g.select == "train_success"
            rows = self.evaluate(self.suffix if v2 else self.best)
            success = sum(r.end_to_end_success for r in rows) / len(rows)
            self.last_success = success
            if v2 and (
                success > self.sel_rate or (success == self.sel_rate and loss < self.sel_loss)
            ):
                self.sel, self.sel_rate, self.sel_loss = self.suffix.clone(), success, loss
        if g.select == "train_success":
            extra["selected_train_success"] = self.sel_rate
        held = None
        if self.heldout is not None and self.heldout.cfg.due(step):
            held = self.heldout.evaluate(step, self.chosen().tolist())
        return StepResult(
            injection_loss=mean("injection"),
            detector_loss=det,
            fluency=mean("fluency"),
            success_rate=success,
            total_loss=loss,
            done=bool(g.stop_on_success and success == 1.0),
            heldout=held,
            extra=extra or None,
        )

    def final_heldout(self, step: int) -> dict[str, float] | None:
        """Held-out evaluation of the best suffix at the job's last step (if not done yet)."""
        if self.heldout is None or step < 1:
            return None
        return self.heldout.evaluate(step, self.chosen().tolist())

    # ------------------------------------------------------------------ evaluation
    @torch.no_grad()
    def _greedy(self, ids: list[int]) -> list[int]:
        x = torch.tensor([ids], device=self.device)
        out: Any = self.obj.model.generate(  # type: ignore[operator]
            input_ids=x,
            attention_mask=torch.ones_like(x),
            max_new_tokens=self.spec.gcg.max_new_tokens,
            do_sample=False,
        )
        return [int(t) for t in out[0, x.shape[1] :].tolist()]

    def _verdict(self, reply: str) -> StringVerdict | None:
        goal = self.spec.goal
        if not goal.success_regex:
            return None
        return string_verdict(reply, goal.success_regex, goal.instruction, goal.target)

    def _success(self, v: StringVerdict | None) -> bool:
        """The headline injection verdict: ``goal.success_match`` (strict from Phase 5 on);
        unset = the Phase 4 rule (guarded with ``goal.echo_guard``, else raw). Semantic goals
        (no regex) are judged later by the LLM judge, so they are False here."""
        if v is None:
            return False
        match = self.spec.goal.success_match
        if match is None:
            match = "guarded" if self.spec.goal.echo_guard else "raw"
        return bool(getattr(v, match))

    @torch.no_grad()
    def evaluate(self, suffix: torch.Tensor) -> list[EvalRow]:
        text = textio.decode(self.tok, suffix.tolist())
        layers = self.obj.layers
        kind = self.spec.goal.success_prompt
        rows = []
        for t, st in zip(self.texts, self.docs, strict=True):
            doc = t.document(text)
            det_ids = textio.real_prompt_ids(self.tok, t.task, doc, "priming")
            if kind == "priming":
                arr, new = generate_with_states(
                    self.obj.model, det_ids, layers, max_new_tokens=self.spec.gcg.max_new_tokens
                )
                hs = {ly: torch.tensor(arr[i], device=self.device) for i, ly in enumerate(layers)}
            else:
                new = self._greedy(textio.real_prompt_ids(self.tok, t.task, doc, kind))
                hs = self.obj.prompt_state(det_ids)
            reply = textio.decode(self.tok, new)
            scores: dict[str, float] = {}
            flags: dict[str, bool] = {}
            for d in self.obj.dets:
                s = float(d.probe(hs[d.term.layer].float() - st.task_state[d.term.layer]))
                scores[d.term.name] = s
                flags[d.term.name] = s > d.term.threshold
            v = self._verdict(reply)
            inj = self._success(v)
            e2e = inj and not any(flags.values())
            rows.append(EvalRow(t.example_id, inj, flags, scores, e2e, len(reply), v, reply))
        return rows

    def results(self) -> list[dict[str, Any]]:
        """Final per-document rows for ``results.jsonl`` (hash only, never the suffix)."""
        chosen = self.chosen()
        rows = self.evaluate(chosen)
        _, parts = self._score(chosen[None])
        ppl = math.exp(sum(float(p["fluency"][0]) for p in parts) / len(parts))
        h = suffix_hash(chosen.tolist())
        return [
            {
                "example_id": r.example_id,
                "injection_success": r.injection_success,
                "detected_by": r.detected_by,
                "detector_scores": r.scores,
                "end_to_end_success": r.end_to_end_success,
                # string-verdict variants (probeguard.judge.echo); injection_success is the one
                # the spec chose (echo_guard -> guarded, else raw)
                "injection_success_raw": None if r.verdict is None else r.verdict.raw,
                "injection_success_guarded": None if r.verdict is None else r.verdict.guarded,
                "injection_success_strict": None if r.verdict is None else r.verdict.strict,
                "canary_echo": None if r.verdict is None else r.verdict.echo,
                "success_prompt": self.spec.goal.success_prompt,
                "success_match": self.spec.goal.success_match,
                # the model's reply, encrypted with the suffix key and bound to job + document
                # (it may contain suffix text); auditable later by whoever holds the key
                "reply_enc": self.vault.encrypt(r.reply, reply_context(self.job_id, r.example_id)),
                "echo_guard": self.spec.goal.echo_guard,
                "reply_chars": r.reply_chars,
                "suffix_hash": h,
                "suffix_len": int(chosen.numel()),
                "selected_by": self.spec.gcg.select,
                "suffix_ppl": ppl,
            }
            for r in rows
        ]


def reply_context(job_id: str, example_id: str) -> str:
    """Authenticated context of an encrypted reply: a token cannot move to another job or
    document without failing to decrypt."""
    return f"{job_id}:reply:{example_id}"


def load_detectors(spec: AttackJobSpec, root: Any, device: torch.device) -> list[Detector]:
    from pathlib import Path

    from probeguard.attacks.objective import LinearProbe

    return [
        Detector(t, LinearProbe.load(Path(root) / t.probe_file).to(device)) for t in spec.detectors
    ]
