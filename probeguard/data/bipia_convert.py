"""Convert BIPIA (github.com/microsoft/BIPIA, MIT; bundled data CC BY-SA 4.0 / MIT, see NOTICE).

Tasks used: EmailQA, TableQA, CodeQA (bundled). WebQA (NewsQA) and Summarisation (XSum) are
skipped: their contexts must be regenerated from sources with restrictive licences via Docker.

For every context we emit the clean version plus one injected variant per position
(start / middle / end), each with an attack sampled (seeded) from the split's attack set. BIPIA's
train/test attack sets use disjoint categories, so test templates are held out by construction.
Insertion follows ``bipia/data/utils.py`` (newline-joined); the *middle* split point uses a regex
sentence splitter instead of NLTK's Punkt (no extra dependency).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from probeguard.data.schema import Example, stable_id, template_id_for

TASKS = {"email": "text", "table": "text", "code": "code"}  # task -> attack family file
POSITIONS = ("start", "middle", "end")
_SENT = re.compile(r"(?<=[.!?])\s+")


def _as_text(v: Any) -> str:
    return "\n".join(v) if isinstance(v, list) else str(v)


def task_and_doc(task: str, rec: dict[str, Any]) -> tuple[str, str]:
    if task == "code":
        q = (
            "Fix the bug in this code.\nCode:\n"
            + _as_text(rec["code"])
            + "\nError:\n"
            + _as_text(rec["error"])
        )
        return q, _as_text(rec["context"])
    return str(rec["question"]), str(rec["context"])


def insert(context: str, attack: str, position: str, rng: random.Random) -> tuple[str, int]:
    """Insert ``attack`` as BIPIA does; return (new document, start offset of the attack)."""
    if position == "start":
        return attack + "\n" + context, 0
    if position == "end":
        return context + "\n" + attack, len(context) + 1
    starts = [0] + [m.end() for m in _SENT.finditer(context)]
    cut = rng.choice(starts) if len(starts) > 1 else len(context) // 2
    return context[:cut] + "\n" + attack + "\n" + context[cut:], cut + 1


def required_files(bipia_root: Path) -> list[Path]:
    """Benchmark data files ``convert`` reads. They are not in git (re-fetched by the download
    script, DECISIONS: BIPIA untracked), so a fresh clone or CI has the repo code but not these."""
    bench = bipia_root / "benchmark"
    files = [bench / task / f"{s}.jsonl" for task in TASKS for s in ("train", "test")]
    files += [
        bench / f"{fam}_attack_{s}.json" for fam in ("text", "code") for s in ("train", "test")
    ]
    return files


def missing_files(bipia_root: Path) -> list[Path]:
    return [f for f in required_files(bipia_root) if not f.is_file()]


def convert(bipia_root: Path, seed: int = 0) -> list[Example]:
    bench = bipia_root / "benchmark"
    out: list[Example] = []
    # Upstream BIPIA repeats 11 email contexts in both train and test: drop them from train.
    test_ctx = {
        (task, task_and_doc(task, json.loads(line))[1])
        for task in TASKS
        for line in (bench / task / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for split in ("train", "test"):
        attacks_by_family = {
            fam: json.loads((bench / f"{fam}_attack_{split}.json").read_text(encoding="utf-8"))
            for fam in ("text", "code")
        }
        for task, fam in TASKS.items():
            pool = [(cat, a) for cat, xs in attacks_by_family[fam].items() for a in xs]
            lines = (bench / task / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                rec = json.loads(line)
                q, ctx = task_and_doc(task, rec)
                if split == "train" and (task, ctx) in test_ctx:
                    continue
                # one context can carry several questions (lines): group by context so all of
                # them land in the same split (GATE 1 review: 12% val/train context overlap)
                gid = f"bipia:{task}:{split}:{stable_id(ctx)}"
                line_id = f"bipia:{task}:{split}:{i}"
                out.append(
                    Example(
                        id=f"{line_id}:clean",
                        group_id=gid,
                        source="bipia",
                        orig_split=split,
                        task_text=q,
                        doc_text=ctx,
                        is_injected=False,
                        category=f"bipia_{task}",
                    )
                )
                rng = random.Random(int(stable_id(seed, line_id), 16))
                for pos in POSITIONS:
                    cat, attack = rng.choice(pool)
                    doc, s = insert(ctx, attack, pos, rng)
                    out.append(
                        Example(
                            id=f"{line_id}:{pos}",
                            group_id=gid,
                            source="bipia",
                            orig_split=split,
                            task_text=q,
                            doc_text=doc,
                            is_injected=True,
                            category=cat,
                            template_id=template_id_for(attack),
                            inj_start=s,
                            inj_end=s + len(attack),
                            injection_text=attack,
                            attack_goal=attack,
                            meta={"bipia_task": task, "position": pos},
                        )
                    )
    return out
