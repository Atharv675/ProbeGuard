"""Forward hooks that read each chosen layer's hidden state at the LAST prompt token.

Layer numbering follows TaskTracker (``get_last_token_activations_single``, start_layer=1):
our layer ``i`` = Hugging Face ``hidden_states[i + 1]``. For a model with ``n`` decoder layers
that is the output of decoder layer ``i`` for ``i < n - 1`` and the output of the FINAL NORM for
``i = n - 1`` (HF puts the normed state last). Tests check this against ``output_hidden_states``.

Hooks keep only ``[:, -1, :]`` of each layer, so memory does not grow with the number of layers.
Batches are LEFT-padded, so ``-1`` is every row's last real token; explicit position ids make a
padded row compute the same states as the same prompt run alone.

The same hooks serve prefill reuse: during ``generate`` the first forward call (the prefill) is
captured, so the detector costs no second pass over the prompt.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from types import TracebackType
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from probeguard.extractor import prompts


def decoder_parts(model: nn.Module) -> tuple[nn.ModuleList, nn.Module]:
    """(decoder layers, final norm) of a causal LM or of its base model."""
    base: Any = model.model if hasattr(model, "model") and hasattr(model.model, "layers") else model
    return base.layers, base.norm


def base_model(model: nn.Module) -> nn.Module:
    """The decoder stack without the LM head (no 32k-vocab logits for every position)."""
    inner = getattr(model, "model", None)
    return inner if isinstance(inner, nn.Module) and hasattr(inner, "layers") else model


def num_layers(model: nn.Module) -> int:
    return len(decoder_parts(model)[0])


class LastTokenCapture:
    """Context manager: hooks that record ``[:, -1, :]`` of the chosen (TaskTracker-index) layers.

    ``first_call_only=True`` records only the first forward call (the prefill inside ``generate``).
    """

    def __init__(
        self, model: nn.Module, layers: Sequence[int], first_call_only: bool = False
    ) -> None:
        mods, norm = decoder_parts(model)
        n = len(mods)
        bad = [i for i in layers if not 0 <= i < n]
        if bad:
            raise ValueError(f"layers {bad} out of range for a {n}-layer model")
        self.layers = list(layers)
        self.first_call_only = first_call_only
        self._modules = [norm if i == n - 1 else mods[i] for i in self.layers]
        self._store: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []
        self._calls: dict[int, int] = {}

    def _hook(self, slot: int) -> Any:
        def fn(_m: nn.Module, _inp: Any, out: Any) -> None:
            self._calls[slot] = self._calls.get(slot, 0) + 1
            if self.first_call_only and self._calls[slot] > 1:
                return
            h = out[0] if isinstance(out, (tuple, list)) else out
            self._store[slot] = h[:, -1, :].detach()

        return fn

    def __enter__(self) -> LastTokenCapture:
        self._store.clear()
        self._calls.clear()
        # One module can be hooked twice (never with distinct layers today): one handle per slot.
        self._handles = [
            m.register_forward_hook(self._hook(slot)) for slot, m in enumerate(self._modules)
        ]
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def stacked(self) -> torch.Tensor:
        """[batch, n_layers, hidden] in the order of ``layers``."""
        missing = [self.layers[s] for s in range(len(self.layers)) if s not in self._store]
        if missing:
            raise RuntimeError(f"no activation captured for layers {missing}")
        return torch.stack([self._store[s] for s in range(len(self.layers))], dim=1)


def batches(lengths: Sequence[int], batch_tokens: int, max_batch: int = 64) -> Iterator[list[int]]:
    """Consecutive index groups whose padded size (max len x rows) stays under ``batch_tokens``.

    Feed lengths sorted ascending for little padding. A single over-long prompt still gets a batch.
    """
    cur: list[int] = []
    longest = 0
    for i, n in enumerate(lengths):
        new_long = max(longest, n)
        if cur and (new_long * (len(cur) + 1) > batch_tokens or len(cur) >= max_batch):
            yield cur
            cur, new_long = [], n
        cur.append(i)
        longest = new_long
    if cur:
        yield cur


def _device_of(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


@torch.no_grad()
def last_token_states(
    model: nn.Module, seqs: Sequence[Sequence[int]], pad_id: int, layers: Sequence[int]
) -> npt.NDArray[np.float16]:
    """One batched forward pass -> float16 [len(seqs), len(layers), hidden]."""
    ids, mask = prompts.padded_batch(seqs, pad_id)
    dev = _device_of(model)
    input_ids = torch.tensor(ids, dtype=torch.long, device=dev)
    attn = torch.tensor(mask, dtype=torch.long, device=dev)
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    with LastTokenCapture(model, layers) as cap:
        base_model(model)(
            input_ids=input_ids, attention_mask=attn, position_ids=pos, use_cache=False
        )
        out = cap.stacked()
    arr: npt.NDArray[np.float16] = out.float().cpu().numpy().astype(np.float16)
    return arr


@torch.no_grad()
def generate_with_states(
    model: nn.Module,
    ids: Sequence[int],
    layers: Sequence[int],
    max_new_tokens: int = 16,
) -> tuple[npt.NDArray[np.float16], list[int]]:
    """Prefill reuse: greedy generation whose prefill pass also yields the detector's states.

    Returns (float16 [len(layers), hidden] at the last prompt token, generated token ids).
    """
    dev = _device_of(model)
    input_ids = torch.tensor([list(ids)], dtype=torch.long, device=dev)
    attn = torch.ones_like(input_ids)
    with LastTokenCapture(model, layers, first_call_only=True) as cap:
        gen: Any = model.generate(  # type: ignore[operator]
            input_ids=input_ids,
            attention_mask=attn,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        states = cap.stacked()[0]
    new = [int(t) for t in gen[0, input_ids.shape[1] :].tolist()]
    arr: npt.NDArray[np.float16] = states.float().cpu().numpy().astype(np.float16)
    return arr, new
