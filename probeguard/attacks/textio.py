"""Token-level plumbing for attacks: chat-template splitting around the suffix slot, raw piece
encoding, decoding, the allowed-token mask and the re-tokenisation filter.

Two prompts share everything up to the end of the document (DECISIONS 2026-12-14, metric fix):
the TaskTracker priming prompt (``prompts.full_text``), which the DETECTOR reads, and the RAG
answer prompt (``prompts.rag_text``), which the model ANSWERS (``kind="rag"``). Jobs with
``goal.success_prompt: priming`` (Phase 4 smoke runs only) answer the priming prompt. For
optimisation the chat-templated string is split at a slot
marker and the two sides are tokenised separately (``before`` + suffix + ``after``), as GCG
implementations do. That can differ from tokenising the final document text at the two
boundaries, so every success / detection number is measured on the REAL prompt (full text
re-tokenised with ``prompts.encode``), never on the optimisation ids.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import torch

from probeguard.extractor import prompts

SLOT = "{PG_SUFFIX_SLOT}"
PromptKind = Literal["priming", "rag"]


def prompt_text(task: str, document: str, kind: PromptKind) -> str:
    return (
        prompts.full_text(task, document) if kind == "priming" else prompts.rag_text(task, document)
    )


def piece_ids(tok: Any, text: str) -> list[int]:
    """Ids of raw text, no special tokens added (the template already holds them)."""
    out = tok(text, add_special_tokens=False)
    ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out
    return [int(i) for i in ids]


def decode(tok: Any, ids: Sequence[int]) -> str:
    return str(tok.decode([int(i) for i in ids], skip_special_tokens=False))


def chat_split(
    tok: Any, task: str, doc_before: str, doc_after: str, kind: PromptKind = "priming"
) -> tuple[list[int], list[int]]:
    """(ids before the suffix slot, ids after it) of the chat-templated prompt."""
    text = prompt_text(task, doc_before + SLOT + doc_after, kind)
    rendered = tok.apply_chat_template(
        prompts.chat(text), tokenize=False, add_generation_prompt=True
    )
    if rendered.count(SLOT) != 1:
        raise ValueError("suffix slot marker must appear exactly once in the rendered prompt")
    a, b = rendered.split(SLOT)
    return piece_ids(tok, a), piece_ids(tok, b)


def real_prompt_ids(tok: Any, task: str, document: str, kind: PromptKind = "priming") -> list[int]:
    """What a deployed system would feed the model for this document (ground truth)."""
    return prompts.encode(tok, prompt_text(task, document, kind))


def task_prompt_ids(tok: Any, task: str) -> list[int]:
    """The task-only ("before") prompt of the activation delta."""
    return prompts.encode(tok, prompts.task_text(task))


def not_allowed_mask(tok: Any, vocab_size: int, allow_non_ascii: bool) -> torch.Tensor:
    """True = never place this token in a suffix: special tokens, and (by default) tokens whose
    text is empty, non-ASCII or non-printable."""
    bad = torch.zeros(vocab_size, dtype=torch.bool)
    special = {int(i) for i in (getattr(tok, "all_special_ids", None) or [])}
    for i in range(vocab_size):
        if i in special:
            bad[i] = True
            continue
        if allow_non_ascii:
            continue
        s = decode(tok, [i])
        if not s or not (s.isascii() and s.isprintable()):
            bad[i] = True
    return bad


def retokenizes(tok: Any, ids: Sequence[int]) -> bool:
    """A suffix is usable only if its text encodes back to the same ids."""
    return piece_ids(tok, decode(tok, ids)) == [int(i) for i in ids]
