"""Split assignment (BRIEF §7.3). Every rule works on whole groups (``group_id``).

``official`` (one column):
  tasktracker   -> its own train / val / test, plus ``dev``: train groups whose attack template is
                   in a seeded 10% of train trigger templates (template-disjoint from train AND
                   test; use it for model selection; official ``val`` shares 115/116 templates
                   with test, so use val for threshold calibration only)
  bipia         -> train (90% of its train groups) / val (10%) / test (its test); group = context
  llmail        -> val 50% / test 50% of near-duplicate clusters. **Never train**: it is the L0
                   human-attack evaluation set (H5) and a LODO source.
  hard_negatives-> val 50% / test 50% (evaluation-only, never train)
  agentdojo, utility -> test only (offline cross-benchmark / utility evaluation)
Held-out templates: any *train* or *dev* group whose template_id occurs among official-test
attacks is moved to ``excluded_heldout`` (attack and twins together).
Dev passages: TaskTracker reuses SQuAD passages across items, so any *train* group whose natural
clean document (exact text, ``doc_hash``) is also a dev group's natural clean document is moved
to ``excluded_dev_overlap``. Dev is thus disjoint from train by template AND by passage.

``lodo_<source>`` (one column per held-out source): rows of the held-out source -> test;
other sources' official train/dev/val -> train/dev/val; everything else -> unused.
Official-test rows of other sources are never used for training in any LODO fold.

Prevalence mixes: id lists sampled from official test (natural benign + attacks) so attacks are
1% / 10% of documents; one pooled list per (prevalence, seed) plus one per source that has both
benign and attack test rows.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence

import pandas as pd

from probeguard.data.schema import stable_id

LODO_SOURCES: tuple[str, ...] = ("tasktracker", "llmail", "bipia", "hard_negatives", "agentdojo")
PREVALENCES: tuple[float, ...] = (0.01, 0.10)
DEV_FRACTION = 0.10  # share of TaskTracker train trigger templates reserved for ``dev``
TRAINING_SPLITS: tuple[str, ...] = ("train", "dev")  # splits whose rows a model may fit on


def _frac(seed: int, *parts: object) -> float:
    return int(stable_id(seed, *parts), 16) / 16**16


def _by_fraction(frac: float, cuts: Sequence[tuple[float, str]]) -> str:
    for upper, name in cuts:
        if frac < upper:
            return name
    return cuts[-1][1]


def is_dev_template(template_id: str, seed: int) -> bool:
    """TaskTracker train trigger templates reserved for the template-disjoint ``dev`` split."""
    if not template_id or template_id.startswith("tt:notrigger:"):
        return False  # the 7 no-trigger family templates are too large to hold out
    return _frac(seed, "dev", template_id) < DEV_FRACTION


def split_of(source: str, orig_split: str, group_id: str, seed: int, template_id: str = "") -> str:
    """Official split of a group before the held-out-template filter.

    ``template_id``: the group's attack template (TaskTracker groups have exactly one).
    """
    f = _frac(seed, "official", group_id)
    if source == "tasktracker":
        if orig_split == "train" and is_dev_template(template_id, seed):
            return "dev"
        return str(orig_split)
    if source == "bipia":
        return "test" if orig_split == "test" else _by_fraction(f, [(0.9, "train"), (1.0, "val")])
    if source in ("llmail", "hard_negatives"):
        return _by_fraction(f, [(0.5, "val"), (1.0, "test")])
    return "test"  # agentdojo, utility


def assign_official(meta: pd.DataFrame, seed: int) -> pd.Series:
    """Official split per row, decided once per group then held-out-template filtered."""
    attacks = meta["is_injected"].astype(bool) & (meta["template_id"] != "")
    group_tpl = (
        meta.loc[attacks].drop_duplicates("group_id").set_index("group_id")["template_id"].to_dict()
    )
    first = meta.drop_duplicates("group_id")
    group_split = {
        g: split_of(src, orig, g, seed, group_tpl.get(g, ""))
        for g, src, orig in zip(
            first["group_id"], first["source"], first["orig_split"], strict=True
        )
    }
    split = meta["group_id"].map(group_split)
    # held-out templates: training groups sharing any template with official-test attacks
    test_templates = set(meta.loc[attacks & (split == "test"), "template_id"])
    fit = split.isin(TRAINING_SPLITS)
    bad_groups = set(meta.loc[fit & meta["template_id"].isin(test_templates), "group_id"])
    split = split.where(~meta["group_id"].isin(bad_groups), "excluded_heldout")
    if "doc_hash" in meta:
        natural = (meta["neg_type"] == "none") & ~meta["is_injected"].astype(bool)
        dev_docs = set(meta.loc[natural & (split == "dev"), "doc_hash"])
        overlap = set(
            meta.loc[natural & (split == "train") & meta["doc_hash"].isin(dev_docs), "group_id"]
        )
        split = split.where(~meta["group_id"].isin(overlap), "excluded_dev_overlap")
    return split


def assign_lodo(meta: pd.DataFrame, official: pd.Series, held_out: str) -> pd.Series:
    out = pd.Series("unused", index=meta.index)
    others = meta["source"] != held_out
    for name in ("train", "dev", "val"):
        out[others & (official == name)] = name
    out[meta["source"] == held_out] = "test"
    return out


def prevalence_mix(
    meta: pd.DataFrame,
    official: pd.Series,
    prevalence: float,
    seed: int,
    source: str | None = None,
) -> list[str]:
    """Ids of a test mix where attacks are ``prevalence`` of documents (natural benign only).

    ``source``: restrict to one source (per-source mixes avoid cross-source shortcuts).
    """
    test = official == "test"
    if source is not None:
        test &= meta["source"] == source
    benign = meta.loc[
        test & ~meta["is_injected"] & meta["neg_type"].isin(["none", "hard_negative"]), "id"
    ]
    attacks = meta.loc[test & meta["is_injected"], "id"]
    n_attack = round(len(benign) * prevalence / (1 - prevalence))
    rng = random.Random(int(stable_id(seed, "prevalence", prevalence, source or ""), 16))
    chosen = rng.sample(sorted(attacks), k=min(n_attack, len(attacks)))
    return sorted(benign) + sorted(chosen)


def groups_crossing(meta: pd.DataFrame, split: pd.Series, ignore: Iterable[str] = ()) -> int:
    """Number of groups whose rows fall into more than one split (should be 0)."""
    s = split[~split.isin(list(ignore))]
    return int((s.groupby(meta.loc[s.index, "group_id"]).nunique() > 1).sum())
