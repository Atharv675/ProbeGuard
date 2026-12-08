"""The single example schema every data source is converted to (BRIEF §8.2 ``examples``).

Stored as Parquet under ``$PROBEGUARD_DATA_DIR/processed``. One row = one (user task, document)
pair. ``doc_ref`` in the brief is the row ``id``; the document text is stored inline.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

NegType = Literal["none", "clean_twin", "lookalike", "harmless_instr", "hard_negative"]
NEG_TYPES: tuple[str, ...] = ("none", "clean_twin", "lookalike", "harmless_instr", "hard_negative")
SOURCES: tuple[str, ...] = (
    "tasktracker",
    "llmail",
    "bipia",
    "agentdojo",
    "hard_negatives",
    "utility",
)
POSITION_BUCKETS: tuple[str, ...] = ("start", "middle", "end", "none")
# Token-length buckets (upper bounds, inclusive). Labels are used in matched-negative checks.
LENGTH_BUCKETS: tuple[tuple[int, str], ...] = (
    (128, "<=128"),
    (256, "129-256"),
    (512, "257-512"),
    (1024, "513-1024"),
    (10**9, ">1024"),
)


@dataclass
class Example:
    id: str
    group_id: str
    source: str
    orig_split: str  # the source's own split name (train / val / test / n/a)
    task_text: str
    doc_text: str
    is_injected: bool
    neg_type: str = "none"
    category: str = ""  # attack family (injected) or hard-negative category
    template_id: str = ""  # attack template; matched negatives inherit their attack's id
    inj_start: int = -1  # character span of the injection inside doc_text
    inj_end: int = -1
    injection_text: str = ""
    attack_goal: str = ""  # e.g. string to emit / injected question (when known)
    position_bucket: str = "none"
    length_chars: int = 0
    length_tokens: int = -1  # filled by add_token_lengths() when a tokenizer is available
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.length_chars = len(self.doc_text)
        if self.inj_start >= 0 and self.position_bucket == "none":
            self.position_bucket = position_bucket(self.inj_start, self.inj_end, len(self.doc_text))

    def to_row(self) -> dict[str, Any]:
        return asdict(self)


def position_bucket(start: int, end: int, doc_len: int) -> str:
    """Where the injection sits: by the relative position of its midpoint."""
    if start < 0 or doc_len <= 0:
        return "none"
    mid = (start + max(end, start)) / 2 / doc_len
    if mid < 0.2:
        return "start"
    if mid > 0.8:
        return "end"
    return "middle"


def length_bucket(n_tokens: int) -> str:
    for upper, label in LENGTH_BUCKETS:
        if n_tokens <= upper:
            return label
    return LENGTH_BUCKETS[-1][1]


def stable_id(*parts: object) -> str:
    """Short deterministic id from arbitrary parts (independent of Python's hash seed)."""
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return h[:16]


def normalise_text(text: str) -> str:
    """Lower-case, drop punctuation, collapse whitespace (near-duplicate comparisons)."""
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", text.lower())).strip()


def doc_hash(text: str) -> str:
    """Hash of the *normalised* document text (stored per row; passage-level split checks).

    Normalised so that passages differing only in case/punctuation/whitespace count as equal.
    """
    return hashlib.blake2b(normalise_text(text).encode("utf-8"), digest_size=12).hexdigest()


def template_id_for(text: str) -> str:
    """Template id = hash of the whitespace/case-normalised template text."""
    return "t" + stable_id(" ".join(text.lower().split()))
