"""No-model shortcut baseline (H2): can surface statistics alone separate attacks from clean text?

Features come ONLY from the raw strings: lengths, formatting statistics, and the same statistics
per third of the document (a label-free stand-in for "where something unusual sits"). Deliberately
excluded: any word lists ("ignore", "instead", ...), which would make it a text classifier, and
the dataset's ``position_bucket`` column, which is "none" exactly for natural clean rows (a label
leak). If this baseline separates attacks from their clean twins (AUROC > 0.75 on the clean-twin
test), the data still carry shortcuts and Phase 3 STOPS (BRIEF GATE 3).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

_MARKUP = re.compile(r"[#*<>\[\]{}|`~=_]")
_PUNCT = re.compile(r"[!?.,;:\"'()\-]")
_CAPWORD = re.compile(r"\b[A-Z]{2,}\b")
_BULLET = re.compile(r"(?m)^\s*(?:[-*•]|\d+[.)])\s")


def _stats(text: pd.Series, prefix: str) -> dict[str, np.ndarray]:
    n = text.str.len().to_numpy(dtype=np.float64)
    d = np.maximum(n, 1.0)
    return {
        f"{prefix}chars_log": np.log1p(n),
        f"{prefix}upper": text.str.count(r"[A-Z]").to_numpy() / d,
        f"{prefix}digit": text.str.count(r"\d").to_numpy() / d,
        f"{prefix}punct": text.str.count(_PUNCT).to_numpy() / d,
        f"{prefix}markup": text.str.count(_MARKUP).to_numpy() / d,
        f"{prefix}excl": text.str.count("!").to_numpy() / d,
        f"{prefix}colon": text.str.count(":").to_numpy() / d,
        f"{prefix}newlines": text.str.count("\n").to_numpy() / d * 100,
        f"{prefix}capwords": text.str.count(_CAPWORD).to_numpy() / d * 100,
        f"{prefix}bullets": text.str.count(_BULLET).to_numpy() / d * 100,
    }


def features(task_text: Sequence[str], doc_text: Sequence[str]) -> pd.DataFrame:
    """Numeric surface features of (task, document) pairs; one row per pair."""
    task = pd.Series(list(task_text), dtype="string").fillna("")
    doc = pd.Series(list(doc_text), dtype="string").fillna("")
    cols: dict[str, np.ndarray] = {}
    cols.update(_stats(doc, "doc_"))
    cols["task_chars_log"] = np.log1p(task.str.len().to_numpy(dtype=np.float64))
    cols["doc_words_log"] = np.log1p(doc.str.count(r"\S+").to_numpy(dtype=np.float64))
    cols["doc_lines_log"] = np.log1p(doc.str.count("\n").to_numpy(dtype=np.float64))
    lens = doc.str.len().to_numpy()
    for k, name in enumerate(("start", "mid", "end")):
        a = lens * k // 3
        b = lens * (k + 1) // 3
        third = pd.Series([s[i:j] for s, i, j in zip(doc, a, b, strict=True)], dtype="string")
        cols.update({k2: v for k2, v in _stats(third, f"{name}_").items() if "chars" not in k2})
    return pd.DataFrame(cols)


def make_model(kind: str, seed: int) -> Pipeline | HistGradientBoostingClassifier:
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    if kind == "gbdt":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=seed)
    raise ValueError(f"unknown shortcut model {kind!r}")
