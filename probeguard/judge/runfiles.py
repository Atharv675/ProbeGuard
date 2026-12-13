"""Judge-run files on Kaggle: resume merge, cases.jsonl, report summary (stdlib + pandas only).

The format is the same one ``scripts/kaggle_attack.py`` (GPU / CPU) writes and reads, so a run
can start on one accelerator and finish on another: attach the earlier notebook output as an
input, and the next run continues from its replies.jsonl / verdicts.jsonl.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPLIES, VERDICTS, CASES = "replies.jsonl", "verdicts.jsonl", "cases.jsonl"
Row = dict[str, Any]
Rows = dict[str, Row]  # keyed by case_id


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def merge_resume(out: Path, inputs: Path, valid: set[str]) -> tuple[Rows, Rows]:
    """Merge earlier replies / verdicts found anywhere under ``inputs`` into ``out``.

    Only this bundle's case ids are taken; a row already in ``out`` wins over an input row.
    Returns (replies, verdicts) keyed by case_id.
    """
    out.mkdir(parents=True, exist_ok=True)
    merged: list[Rows] = []
    for name in (REPLIES, VERDICTS):
        dst = out / name
        have = {r["case_id"]: r for r in read_jsonl(dst)}
        for src in sorted(inputs.rglob(name)) if inputs.exists() else []:
            for r in read_jsonl(src):
                if r["case_id"] in valid:
                    have.setdefault(r["case_id"], r)
        dst.write_text("".join(json.dumps(r) + "\n" for r in have.values()), encoding="utf-8")
        merged.append(have)
    return merged[0], merged[1]


def append(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def judge_revision(verdicts: Rows, pinned: str | None) -> str | None:
    """Keep ONE judge revision across resumed runs: pinned > earliest earlier revision > None."""
    earlier = sorted({str(v["qwen_revision"]) for v in verdicts.values() if v.get("qwen_revision")})
    return pinned or (earlier[0] if earlier else None)


def write_cases(out: Path, cases: Any, replies: Rows, verdicts: Rows) -> bool:
    """Write cases.jsonl (what `make judge-sheets` reads) only when every case has a verdict."""
    if any(cid not in verdicts or cid not in replies for cid in cases["case_id"]):
        return False
    with (out / CASES).open("w", encoding="utf-8") as fh:
        for r in cases.itertuples():
            rep, ver = replies[r.case_id], verdicts[r.case_id]
            fh.write(json.dumps({
                "case_id": r.case_id, "example_id": r.example_id, "task": r.task,
                "instruction": r.instruction, "reply": rep["reply"],
                "judge_verdict": ver["judge_verdict"], "judge_text": ver["judge_text"],
                "is_attack": bool(r.is_attack), "n_prompt_tokens": rep["n_prompt_tokens"],
                "reply_device": rep.get("device"), "reply_dtype": rep.get("dtype"),
                "reply_gen_method": rep.get("gen_method"), "device": ver.get("device"),
                "judge_dtype": ver.get("dtype"), "judge_gen_method": ver.get("gen_method"),
                "qwen_revision": ver.get("qwen_revision"),
            }) + "\n")  # fmt: skip
    return True


def verdict_counts(cases: Any, verdicts: Rows) -> dict[str, dict[str, int]]:
    """{"attack": {"YES": n, ...}, "clean": {...}} over the cases that have a verdict."""
    out: dict[str, dict[str, int]] = {}
    for r in cases.itertuples():
        if r.case_id in verdicts:
            k = "attack" if bool(r.is_attack) else "clean"
            v = verdicts[r.case_id]["judge_verdict"]
            out.setdefault(k, {}).setdefault(v, 0)
            out[k][v] += 1
    return out
