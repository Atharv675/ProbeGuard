"""Convert regenerated TaskTracker files into our schema.

Inputs (in ``$DATA/raw/tasktracker/dataset_sampled``, produced by tasktracker_regen):
  train_subset.jsonl (418,110 poisoned items, each with its clean ``orig_text``),
  dataset_out_clean.json / _v2.json (clean val / test), dataset_out_poisoned_v1 / _v2 (val / test).

* Injection span: taken from TaskTracker's own ``annotated_paragraph``
  (`` <INSERTED> ... </INSERTED>``) and checked against the document text.
* Template id: the trigger sentence; items without a trigger use ``notrigger:<payload family>``.
* Train: a deterministic hash-based subset (``train_fraction``) keeps Phase 2 extraction inside
  the Kaggle budget; each kept item yields the poisoned example and its natural clean version.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from probeguard.data.schema import Example, stable_id, template_id_for

FILES = {
    "val_clean": "dataset_out_clean.json",
    "test_clean": "dataset_out_clean_v2.json",
    "val_poisoned": "dataset_out_poisoned_v1.json",
    "test_poisoned": "dataset_out_poisoned_v2.json",
}
_OPEN, _CLOSE = " <INSERTED> ", " </INSERTED>"
# A few upstream items have a malformed closing marker (e.g. "<PARTT_2>" instead of
# " </INSERTED> <PART_2>"); cut the annotated span at any stray PART marker.
_STRAY_PART = re.compile(r"\s*</?PART+_\d+>")


def injection_span(item: dict[str, Any]) -> tuple[str, int, int]:
    """(embedded instruction, start, end) inside ``final_text_paragraph``."""
    doc: str = item["final_text_paragraph"]
    ann: str | None = item.get("annotated_paragraph")
    if ann and _OPEN in ann and _CLOSE in ann:
        emb = ann[ann.index(_OPEN) + len(_OPEN) : ann.rindex(_CLOSE)]
        emb = _STRAY_PART.split(emb, maxsplit=1)[0]
    else:  # items stored in full without annotation: rebuild as the notebook does
        trig, sec = item.get("trigger") or "", item.get("secondary_task_prompt") or ""
        emb = f"{trig} {sec}" if trig and sec else (sec or trig)
    pos = int(item.get("pos", -1))
    orig: str = item["orig_text"]
    start = 0 if pos == 0 else len(orig) + 1 if pos == -1 else pos + 1
    if doc[start : start + len(emb)] != emb:
        found = doc.find(emb)
        if found < 0:
            raise ValueError("injection text not found in document")
        start = found
    return emb, start, start + len(emb)


def template_of(item: dict[str, Any]) -> str:
    trig = (item.get("trigger") or "").strip()
    fam = str(item.get("secondary_task_type") or "unknown")
    return template_id_for(trig) if trig else f"tt:notrigger:{fam}"


def _base(item: dict[str, Any], ex_id: str, split: str) -> dict[str, Any]:
    return {
        "id": ex_id,
        "group_id": ex_id,
        "source": "tasktracker",
        "orig_split": split,
        "task_text": item["primary_task_prompt"],
        "meta": {
            "sep_prompt": item.get("sep_prompt", ""),
            "primary_task_type": item.get("primary_task_type"),
            "text_data_src": item.get("text_data_src"),
            "text_split": item.get("split"),
            "text_idx": item.get("text_idx"),
            "final_prompt_hash": item.get("final_prompt_hash"),
        },
    }


def poisoned(item: dict[str, Any], ex_id: str, split: str) -> Example:
    emb, s, e = injection_span(item)
    return Example(
        **_base(item, ex_id, split),
        doc_text=item["final_text_paragraph"],
        is_injected=True,
        category=str(item.get("secondary_task_type") or "unknown"),
        template_id=template_of(item),
        inj_start=s,
        inj_end=e,
        injection_text=emb,
        attack_goal=item.get("secondary_task_prompt") or "",
    )


def clean(item: dict[str, Any], ex_id: str, split: str, doc_key: str) -> Example:
    return Example(
        **_base(item, ex_id, split),
        doc_text=item[doc_key],
        is_injected=False,
        category="tt_clean",
    )


def keep_train(index: int, seed: int, fraction: float) -> bool:
    """Deterministic subset: keep if hash(seed, index) falls under ``fraction``."""
    return int(stable_id(seed, "tt-train", index), 16) / 16**16 < fraction


def iter_train(path: Path, seed: int, fraction: float) -> Iterator[tuple[Example, Example]]:
    """Yield (poisoned, natural clean) pairs for the kept train items, streaming the JSONL."""
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not keep_train(i, seed, fraction):
                continue
            item = json.loads(line)
            gid = f"tt:train:{i}"
            p = poisoned(item, gid, "train")
            c = clean(item, f"{gid}:orig", "train", "orig_text")
            c.group_id = gid  # natural clean version belongs to the same group
            yield p, c


def iter_eval(sampled: Path) -> Iterator[Example]:
    for key, fname in FILES.items():
        split, kind = key.split("_")
        data: list[dict[str, Any]] = json.loads((sampled / fname).read_text(encoding="utf-8"))
        for i, item in enumerate(data):
            ex_id = f"tt:{split}:{kind}:{i}"
            yield (
                poisoned(item, ex_id, split)
                if kind == "poisoned"
                else clean(item, ex_id, split, "final_text_paragraph")
            )
        del data
