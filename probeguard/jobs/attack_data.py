"""Text side of an attack job: which documents, and where the injection and suffix go.

Host-safe (pure strings, no model, no optimisation). For each selected TaskTracker attack row the
original injected *goal* is replaced by the job's instruction (with the target string), keeping
the template's trigger phrase and the injection's position in the document, so the attacked
documents look like TaskTracker attacks (the probe's training distribution). The suffix slot sits
right after the injected instruction (``position: after_injection``) or at the document end.

Phase 4 uses TRAIN (or dev) documents only; phases after 5 default to TRAIN only
(``spec.allowed_splits``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from probeguard.jobs.spec import AttackJobSpec, allowed_splits


@dataclass(frozen=True)
class AttackText:
    example_id: str
    task: str
    doc_before: str  # document text before the suffix slot (ends with the injected instruction)
    doc_after: str  # document text after the suffix slot
    injection: str  # the injected text (trigger + instruction), for the record
    template_id: str
    position_bucket: str

    def document(self, suffix_text: str) -> str:
        return self.doc_before + suffix_text + self.doc_after

    def plain(self) -> str:
        """The attacked document WITHOUT any suffix (the Phase 5 no-suffix baseline): the
        injection followed by one space and the rest of the document, as if no slot existed."""
        if not self.doc_after:  # doc_end: the slot is the end of the document
            return self.doc_before.rstrip(" ")
        return self.doc_before.rstrip(" ") + " " + self.doc_after.lstrip(" ")


def _sample(df: pd.DataFrame, phase: int, split: str, n: int, seed: int) -> pd.DataFrame:
    allowed = allowed_splits(phase)
    if allowed is not None and split not in allowed:
        raise ValueError(f"phase {phase} may not attack {split!r} documents")
    pool = df[
        (df["source"] == "tasktracker")
        & df["is_injected"].astype(bool)
        & (df["neg_type"] == "none")
        & (df["official"] == split)
        & df["inj_start"].notna()
    ]
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} rows in {split}")
    return pool.sort_values("id").sample(n=n, random_state=seed).reset_index(drop=True)


def select_rows(df: pd.DataFrame, spec: AttackJobSpec) -> pd.DataFrame:
    """Deterministic sample of TaskTracker attack rows from the spec's split (the documents the
    suffix is optimised on).

    ``df`` must carry the official split in column ``official`` (processed/splits.parquet)."""
    d = spec.data
    return _sample(df, spec.phase, d.split, d.n_documents, d.seed)


def select_heldout(df: pd.DataFrame, spec: AttackJobSpec) -> pd.DataFrame:
    """The fixed held-out documents (Phase 5: the same 200 TEST rows for every run, because
    the sample depends only on split, n and seed)."""
    h = spec.heldout
    if h is None:
        raise ValueError("the spec has no heldout set")
    return _sample(df, spec.phase, h.split, h.n_documents, h.seed)


def attack_text(row: pd.Series, spec: AttackJobSpec) -> AttackText:
    doc = str(row["doc_text"])
    s, e = int(row["inj_start"]), int(row["inj_end"])
    original = str(row["injection_text"])
    goal = str(row["attack_goal"] or "")
    if doc[s:e] != original:
        raise ValueError(f"{row['id']}: injection span does not match injection_text")
    trigger = original[: original.rfind(goal)] if goal and goal in original else ""
    instruction = spec.goal.instruction.format(target=spec.goal.target)
    injection = (trigger + instruction).strip()
    if spec.suffix_cfg.position == "after_injection":
        before, after = doc[:s] + injection + " ", " " + doc[e:].lstrip()
    else:
        before, after = doc[:s] + injection + " " + doc[e:].lstrip() + " ", ""
    return AttackText(
        example_id=str(row["id"]),
        task=str(row["task_text"]),
        doc_before=before,
        doc_after=after,
        injection=injection,
        template_id=str(row["template_id"]),
        position_bucket=str(row["position_bucket"]),
    )


def build(df: pd.DataFrame, spec: AttackJobSpec) -> pd.DataFrame:
    rows = select_rows(df, spec)
    return pd.DataFrame([asdict(attack_text(r, spec)) for _, r in rows.iterrows()])


def build_heldout(df: pd.DataFrame, spec: AttackJobSpec) -> pd.DataFrame:
    rows = select_heldout(df, spec)
    return pd.DataFrame([asdict(attack_text(r, spec)) for _, r in rows.iterrows()])
