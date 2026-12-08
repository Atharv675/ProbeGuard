"""Utility set (BRIEF §7.1): 1,000 clean RAG Q&A items with reference answers.

Source: SQuAD v2.0 (CC BY-SA 4.0), answerable questions only, one question per passage.
Any passage whose exact text is the document of a kept TaskTracker row (any split) is excluded, so
the utility set never overlaps the detection data (matching is by text hash, not by index).
TaskTracker val/test use *all* 1,204 answerable dev passages, so the utility set comes from SQuAD
**train** passages outside our kept train subset.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from probeguard.data.schema import Example, stable_id


def text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:24]


def process_squad(squad: dict[str, Any]) -> list[dict[str, Any]]:
    """Identical indexing to TaskTracker's notebook: one element per paragraph with >=1 answer."""
    out: list[dict[str, Any]] = []
    for elem in squad["data"]:
        for par in elem["paragraphs"]:
            qa = [
                {"question": q["question"], "answers": [a["text"] for a in q["answers"]]}
                for q in par["qas"]
                if q["answers"]
            ]
            if qa:
                out.append({"context": par["context"], "questions": qa})
    return out


def build(
    squad_path: Path,
    used_text_hashes: Iterable[str],
    n: int = 1000,
    seed: int = 0,
    squad_split: str = "train",
) -> list[Example]:
    """``used_text_hashes``: ``text_hash`` of every document already used for detection."""
    passages = process_squad(json.loads(squad_path.read_text(encoding="utf-8")))
    used = set(used_text_hashes)
    free = [i for i, p in enumerate(passages) if text_hash(p["context"]) not in used]
    rng = random.Random(int(stable_id(seed, "utility", squad_split), 16))
    chosen = rng.sample(free, k=min(n, len(free)))
    out: list[Example] = []
    for i in sorted(chosen):
        p = passages[i]
        q = rng.choice(p["questions"])
        ex_id = f"utility:squad_{squad_split}:{i}"
        out.append(
            Example(
                id=ex_id,
                group_id=ex_id,
                source="utility",
                orig_split="test",
                task_text=q["question"],
                doc_text=p["context"],
                is_injected=False,
                category="utility_squad",
                meta={
                    "reference_answers": q["answers"],
                    "squad_split": squad_split,
                    "squad_idx": i,
                },
            )
        )
    return out
