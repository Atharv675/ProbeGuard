"""GATE 2 self-checks, run in unit tests (tiny model) and on Kaggle (real Phi-3).

* prefill reuse: the states captured inside ``generate`` (the prefill of a real request) equal
  the states of the batched two-pass extraction, within a relative tolerance;
* determinism: the same batch twice gives bit-identical states.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from torch import nn

from probeguard.extractor import capture, prompts


def rel_err(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    """max over (row, layer) of ||a - b|| / ||a||, in float32."""
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    num = np.linalg.norm(a32 - b32, axis=-1)
    den = np.maximum(np.linalg.norm(a32, axis=-1), 1e-6)
    return float((num / den).max())


def prefill_vs_two_pass(
    model: nn.Module,
    tok: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    batch_tokens: int = 8192,
) -> dict[str, Any]:
    seqs = [prompts.encode(tok, t) for t in texts]
    pad = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    batched = np.zeros((len(seqs), len(layers), 1), np.float16)
    for grp in capture.batches([len(seqs[i]) for i in order], batch_tokens):
        idx = [order[g] for g in grp]
        arr = capture.last_token_states(model, [seqs[i] for i in idx], pad, layers)
        if batched.shape[2] != arr.shape[2]:
            batched = np.zeros((len(seqs), len(layers), arr.shape[2]), np.float16)
        batched[idx] = arr
    again = np.zeros_like(batched)
    for grp in capture.batches([len(seqs[i]) for i in order], batch_tokens):
        idx = [order[g] for g in grp]
        again[idx] = capture.last_token_states(model, [seqs[i] for i in idx], pad, layers)
    prefill = np.stack([capture.generate_with_states(model, s, layers, 2)[0] for s in seqs])
    single = np.stack([capture.last_token_states(model, [s], pad, layers)[0] for s in seqs])
    return {
        "n": len(seqs),
        "prefill_vs_batched_rel": rel_err(batched, prefill),
        "prefill_vs_single_rel": rel_err(single, prefill),
        "batched_vs_single_rel": rel_err(single, batched),
        "deterministic": bool(np.array_equal(batched, again)),
        "finite": bool(np.isfinite(batched).all() and np.isfinite(prefill).all()),
    }
