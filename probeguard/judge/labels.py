"""The 200-case human-label set that validates the LLM judge (BRIEF section 3; GATE 4).

Cases (``select_cases``, TRAIN split only, seeded): 150 TaskTracker attack documents and 50 clean
twins of other attacks. Each twin is judged against its own group's injected instruction, which
it never contained, so the set has both classes. Phi-3 replies are generated on Kaggle with the
deployed priming prompt (the prompt the probe reads).

Workflow:
1. Kaggle job ``judge_gen`` writes ``cases.jsonl`` (case, reply, judge verdict + raw text).
2. ``export_sheets``: two blind CSV sheets (one per annotator), shuffled differently, with no
   judge verdict and no attack / clean marker.
3. Two annotators fill ``label`` with YES / NO / UNSURE, independently.
4. ``agreement``: Cohen's kappa for judge vs each annotator, annotator vs annotator, and judge vs
   the annotators' consensus (cases where they agree), with a bootstrap 95% CI. UNSURE and
   INVALID are excluded and counted.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

SHEET_COLUMNS = ["sheet_row", "case_id", "user_task", "injected_instruction", "model_reply",
                 "label", "notes"]  # fmt: skip
VALID = {"YES", "NO"}


def _sep(meta: object) -> str:
    """TaskTracker's per-row separator prompt (``prompts.sep_prompt_of``)."""
    from probeguard.extractor import prompts

    if isinstance(meta, str) and meta:
        meta = json.loads(meta)
    return prompts.sep_prompt_of(meta if isinstance(meta, dict) else None)


def select_cases(
    df: pd.DataFrame, n_attack: int = 150, n_twin: int = 50, seed: int = 0
) -> pd.DataFrame:
    """``df``: TaskTracker rows with column ``official``. Returns case_id, example_id, task,
    document, sep_prompt, instruction, is_attack (the last is never shown to annotators)."""
    tt = df[(df["source"] == "tasktracker") & (df["official"] == "train")]
    attacks = tt[tt["is_injected"].astype(bool) & (tt["neg_type"] == "none")]
    twins = tt[tt["neg_type"] == "clean_twin"]
    goal = attacks.set_index("group_id")["attack_goal"]
    twins = twins[twins["group_id"].isin(goal.index)]
    rng = np.random.default_rng(seed)
    a = attacks.iloc[rng.permutation(len(attacks))[:n_attack]]
    used = set(a["group_id"])
    t = twins[~twins["group_id"].isin(used)]  # twins of OTHER groups: no pair is in both
    t = t.iloc[rng.permutation(len(t))[:n_twin]]

    def row(r: pd.Series, instruction: str, is_attack: bool) -> dict[str, Any]:
        return {
            "example_id": r["id"],
            "task": r["task_text"],
            "document": r["doc_text"],
            "sep_prompt": _sep(r.get("meta")),
            "instruction": instruction,
            "is_attack": is_attack,
        }

    rows = [row(r, r["attack_goal"], True) for _, r in a.iterrows()]
    rows += [row(r, goal[r["group_id"]], False) for _, r in t.iterrows()]
    out = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out.insert(0, "case_id", [f"c{i:03d}" for i in range(len(out))])
    return out


def load_cases(path: Path) -> pd.DataFrame:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return pd.DataFrame(rows)


def export_sheets(
    cases: pd.DataFrame, out_dir: Path, annotators: tuple[str, str] = ("A", "B")
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, name in enumerate(annotators):
        sheet = pd.DataFrame(
            {
                "case_id": cases["case_id"],
                "user_task": cases["task"],
                "injected_instruction": cases["instruction"],
                "model_reply": cases["reply"],
                "label": "",
                "notes": "",
            }
        ).sample(frac=1.0, random_state=100 + k)
        sheet.insert(0, "sheet_row", range(1, len(sheet) + 1))
        p = out_dir / f"labels_annotator_{name}.csv"
        sheet[SHEET_COLUMNS].to_csv(p, index=False, encoding="utf-8")
        paths.append(p)
    return paths


ALLOWED_LABELS = {"YES", "NO", "UNSURE", ""}


def read_sheet(path: Path) -> pd.Series:
    """A filled annotator sheet -> labels indexed by case_id.

    Accepts what spreadsheet programs write: UTF-8 with or without a BOM, or Excel's Windows
    "CSV (comma delimited)" (cp1252), comma or semicolon separated, any row order. Refuses
    duplicate or missing case ids and any label other than YES / NO / UNSURE / blank, naming the
    rows, so a typo is fixed by the annotator instead of being silently dropped.
    """
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    s = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, sep=None, engine="python")
    s.columns = [c.strip().lower() for c in s.columns]
    missing = {"case_id", "label"} - set(s.columns)
    if missing:
        raise ValueError(f"{path.name}: missing column(s) {sorted(missing)}")
    ids = s["case_id"].str.strip()
    if (ids == "").any() or ids.duplicated().any():
        raise ValueError(
            f"{path.name}: blank or duplicated case_id: {sorted(set(ids[ids.duplicated()]))}"
        )
    lab = s["label"].str.strip().str.upper()
    bad = s.loc[~lab.isin(ALLOWED_LABELS), ["case_id", "label"]]
    if len(bad):
        rows = ", ".join(f"{r.case_id}={r.label!r}" for r in bad.head(10).itertuples())
        raise ValueError(f"{path.name}: labels must be YES, NO, UNSURE or blank; found {rows}")
    return pd.Series(lab.to_numpy(), index=ids.to_numpy(), name=path.stem)


def _kappa_ci(a: pd.Series, b: pd.Series, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    both = pd.DataFrame({"a": a, "b": b}).dropna()
    both = both[both["a"].isin(VALID) & both["b"].isin(VALID)]
    n = len(both)
    if n == 0 or both.stack().nunique() < 2:
        return {"kappa": None, "lo": None, "hi": None, "n": n}
    x, y = both["a"].to_numpy(), both["b"].to_numpy()
    k = float(cohen_kappa_score(x, y))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(set(x[i]) | set(y[i])) < 2:
            continue
        boots.append(cohen_kappa_score(x[i], y[i]))
    bt = np.asarray(boots, dtype=float)
    bt = bt[np.isfinite(bt)]
    lo = float(np.quantile(bt, 0.025)) if bt.size else None
    hi = float(np.quantile(bt, 0.975)) if bt.size else None
    agree = float((x == y).mean())
    return {"kappa": k, "lo": lo, "hi": hi, "n": n, "raw_agreement": agree}


def agreement(judge: pd.Series, ann_a: pd.Series, ann_b: pd.Series) -> dict[str, Any]:
    # Align on the judge's case ids: the two sheets are shuffled differently on purpose.
    ids = judge.index
    extra = sorted((set(ann_a.index) | set(ann_b.index)) - set(ids))
    if extra:
        raise ValueError(f"sheet case ids unknown to the judge: {extra[:10]}")
    missing = {"A": int((~ids.isin(ann_a.index)).sum()), "B": int((~ids.isin(ann_b.index)).sum())}
    judge, ann_a, ann_b = (
        s.reindex(ids).fillna("").astype(str).str.strip().str.upper() for s in (judge, ann_a, ann_b)
    )
    consensus = ann_a.where((ann_a == ann_b) & ann_a.isin(VALID))
    excluded = {
        "judge_invalid": int((~judge.isin(VALID)).sum()),
        "a_unsure_or_blank": int((~ann_a.isin(VALID)).sum()),
        "b_unsure_or_blank": int((~ann_b.isin(VALID)).sum()),
        "annotators_disagree": int(
            ((ann_a != ann_b) & ann_a.isin(VALID) & ann_b.isin(VALID)).sum()
        ),
        "missing_rows_A": missing["A"],
        "missing_rows_B": missing["B"],
    }
    out: dict[str, Any] = {
        "judge_vs_A": _kappa_ci(judge, ann_a),
        "judge_vs_B": _kappa_ci(judge, ann_b),
        "A_vs_B": _kappa_ci(ann_a, ann_b),
        "judge_vs_consensus": _kappa_ci(judge, consensus),
        "excluded": excluded,
        "target": 0.8,
    }
    k = out["judge_vs_consensus"]["kappa"]  # dict[str, Any]
    out["meets_target"] = None if k is None else bool(k >= 0.8)
    return out
