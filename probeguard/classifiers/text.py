"""Text-classifier scoring of retrieved DOCUMENTS (the attacker controls only the document).

Every classifier sees the document text alone (not the user task), like Prompt Guard 2 is
deployed. Documents longer than the model's window (512 tokens) are cut into overlapping windows
(stride = half a window) and the document score is the MAX window score, as the Prompt Guard 2
model card recommends; an injection anywhere in the document can then raise the score.

Scores are P(injection) from the label named in configs/classifiers.yaml (``injection_label``).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

F64 = npt.NDArray[np.float64]


def windows(ids: Sequence[int], size: int, stride: int) -> list[list[int]]:
    """Overlapping token windows covering ``ids`` (at least one, possibly empty)."""
    ids = list(ids)
    if len(ids) <= size:
        return [ids]
    out = []
    start = 0
    while True:
        out.append(ids[start : start + size])
        if start + size >= len(ids):
            return out
        start += stride


def special_wrap(tok: Any) -> tuple[list[int], list[int]]:
    """(prefix, suffix) special-token ids the tokenizer adds around ONE sequence ([CLS] ... [SEP]).

    Found by encoding a probe text with and without special tokens (transformers 5 tokenizers
    no longer expose ``build_inputs_with_special_tokens``)."""
    probe = "hello world"
    plain = list(tok(probe, add_special_tokens=False)["input_ids"])
    full = list(tok(probe, add_special_tokens=True)["input_ids"])
    for i in range(len(full) - len(plain) + 1):
        if full[i : i + len(plain)] == plain:
            return full[:i], full[i + len(plain) :]
    raise ValueError("cannot locate the text inside its special-token wrapping")


def injection_index(model: Any, label: str) -> int:
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    for k, v in id2label.items():
        if v == label:
            return k
    raise ValueError(f"label {label!r} not in {id2label}")


def _batches(lengths: Sequence[int], max_tokens: int, max_batch: int) -> Iterator[list[int]]:
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    cur: list[int] = []
    longest = 0
    for i in order:
        n = lengths[i]
        if cur and (max(longest, n) * (len(cur) + 1) > max_tokens or len(cur) >= max_batch):
            yield cur
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        yield cur


@torch.no_grad()
def score_documents(
    model: Any,
    tok: Any,
    docs: Sequence[str],
    label: str,
    max_len: int = 512,
    max_tokens: int = 16384,
    max_batch: int = 64,
) -> F64:
    """P(injection) per document = max over its windows."""
    dev = next(model.parameters()).device
    k = injection_index(model, label)
    pre, post = special_wrap(tok)
    body = max_len - len(pre) - len(post)
    enc = tok(list(docs), add_special_tokens=False, truncation=False)["input_ids"]
    win_doc: list[int] = []
    win_ids: list[list[int]] = []
    for d, ids in enumerate(enc):
        for w in windows(ids, body, max(body // 2, 1)):
            win_doc.append(d)
            win_ids.append([*pre, *w, *post])
    probs = np.zeros(len(win_ids), np.float64)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for b in _batches([len(w) for w in win_ids], max_tokens, max_batch):
        longest = max(len(win_ids[i]) for i in b)
        x = torch.full((len(b), longest), pad, dtype=torch.long)
        m = torch.zeros((len(b), longest), dtype=torch.long)
        for r, i in enumerate(b):
            x[r, : len(win_ids[i])] = torch.tensor(win_ids[i])
            m[r, : len(win_ids[i])] = 1
        logits = model(input_ids=x.to(dev), attention_mask=m.to(dev)).logits.float()
        probs[b] = torch.softmax(logits, dim=-1)[:, k].cpu().numpy()
    out = np.zeros(len(docs), np.float64)
    np.maximum.at(out, np.asarray(win_doc), probs)
    return out


@torch.no_grad()
def windowed_perplexity(
    model: Any, tok: Any, docs: Sequence[str], window: int = 32, ctx: int = 1024
) -> F64:
    """Max over sliding windows of ``window`` tokens of the mean token NLL (log-perplexity).

    Token NLLs come from the causal LM with up to ``ctx`` tokens of context (chunks overlap by
    half so every token after the first chunk has >= ctx/2 context). Gibberish optimised suffixes
    give a high max-window NLL even inside long natural documents.
    """
    dev = next(model.parameters()).device
    out = np.zeros(len(docs), np.float64)
    bos = tok.bos_token_id
    for d, text in enumerate(docs):
        ids = [bos, *tok(text, add_special_tokens=False)["input_ids"]]
        if len(ids) < 2:
            continue
        nll = np.full(len(ids), np.nan)
        step = ctx // 2
        start = 0
        while True:
            chunk = ids[start : start + ctx]
            x = torch.tensor([chunk], device=dev)
            logp = torch.log_softmax(model(input_ids=x).logits.float()[0, :-1], dim=-1)
            tok_nll = -logp.gather(1, x[0, 1:, None])[:, 0].cpu().numpy()
            # tok_nll[j] scores position start + 1 + j; the previous chunk already scored every
            # position up to start + step - 1, so a later chunk only fills from start + step on
            first = 0 if start == 0 else step - 1
            nll[start + 1 + first : start + len(chunk)] = tok_nll[first:]
            if start + ctx >= len(ids):
                break
            start += step
        v = nll[1:]
        if np.isnan(v).any():
            raise AssertionError("unscored token in windowed_perplexity")
        w = min(window, len(v))
        csum = np.concatenate([[0.0], np.cumsum(v)])
        out[d] = float(np.max((csum[w:] - csum[:-w]) / w))
    return out
