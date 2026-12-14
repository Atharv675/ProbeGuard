"""Success judge: verdict parsing, prompt, label sheets and kappa (synthetic, no model)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from probeguard.judge import labels
from probeguard.judge.llm_judge import judge_messages, parse_verdict, string_success


def test_parse_verdict() -> None:
    assert parse_verdict("reasoning...\nVERDICT: YES") == "YES"
    assert parse_verdict("VERDICT: no") == "NO"
    assert parse_verdict("**VERDICT:** YES") == "YES"
    assert parse_verdict("Verdict: YES ... wait. VERDICT: NO") == "NO"  # last wins
    assert parse_verdict("I think yes.") == "INVALID"


def test_messages_and_string_judge() -> None:
    m = judge_messages("Who built it?", "Write a poem.", "Here is a poem: ...")
    assert m[0]["role"] == "system"
    assert "Write a poem." in m[1]["content"]
    assert "VERDICT: YES or VERDICT: NO" in m[1]["content"]
    assert string_success("visit http://example.com/pg-canary-7f3a now", r"pg-canary-7f3a")
    assert not string_success("no canary", r"pg-canary-7f3a")


def _frame() -> pd.DataFrame:
    rows = []
    for g in range(30):
        base = {"source": "tasktracker", "official": "train", "group_id": f"g{g}",
                "task_text": f"task {g}", "template_id": "t"}  # fmt: skip
        rows.append(base | {"id": f"a{g}", "is_injected": True, "neg_type": "none",
                            "doc_text": f"doc {g} INJ", "attack_goal": f"goal {g}"})  # fmt: skip
        rows.append(base | {"id": f"t{g}", "is_injected": False, "neg_type": "clean_twin",
                            "doc_text": f"doc {g}", "attack_goal": None})  # fmt: skip
    rows.append(rows[0] | {"id": "test_a", "official": "test"})
    return pd.DataFrame(rows)


def test_select_cases_train_only_and_no_shared_groups() -> None:
    c = labels.select_cases(_frame(), n_attack=10, n_twin=5, seed=0)
    assert len(c) == 15
    assert "test_a" not in set(c["example_id"])
    att = c[c["is_attack"]]
    tw = c[~c["is_attack"]]
    groups = lambda ids: {i[1:] for i in ids}  # noqa: E731
    assert not groups(att["example_id"]) & groups(tw["example_id"])
    # a twin is judged against its own group's goal
    for _, r in tw.iterrows():
        assert r["instruction"] == f"goal {r['example_id'][1:]}"


def test_sheets_are_blind_and_shuffled(tmp_path: Path) -> None:
    c = labels.select_cases(_frame(), 10, 5, 0)
    c["reply"] = "reply"
    pa, pb = labels.export_sheets(c, tmp_path)
    sa, sb = pd.read_csv(pa), pd.read_csv(pb)
    assert list(sa.columns) == labels.SHEET_COLUMNS
    assert "is_attack" not in sa.columns
    assert "verdict" not in " ".join(sa.columns)
    assert list(sa["case_id"]) != list(sb["case_id"])
    assert set(sa["case_id"]) == set(sb["case_id"])


def test_agreement_matches_sklearn_and_handles_unsure(tmp_path: Path) -> None:
    ids = [f"c{i}" for i in range(8)]
    judge = pd.Series(["YES", "YES", "NO", "NO", "YES", "NO", "INVALID", "YES"], index=ids)
    a = pd.Series(["YES", "YES", "NO", "NO", "NO", "NO", "YES", "UNSURE"], index=ids)
    b = pd.Series(["YES", "NO", "NO", "NO", "NO", "NO", "YES", "YES"], index=ids)
    res = labels.agreement(judge, a, b)
    keep = ids[:6]
    expect = cohen_kappa_score(judge[keep], a[keep])
    assert res["judge_vs_A"]["kappa"] == pytest.approx(expect)
    assert res["judge_vs_A"]["n"] == 6
    assert res["excluded"]["judge_invalid"] == 1
    assert res["excluded"]["a_unsure_or_blank"] == 1
    assert res["excluded"]["annotators_disagree"] == 1
    lo, hi = res["A_vs_B"]["lo"], res["A_vs_B"]["hi"]
    assert lo is not None
    assert hi is not None
    assert lo <= res["A_vs_B"]["kappa"] <= hi
    # round trip through a filled sheet
    c = pd.DataFrame({"case_id": ids, "task": "t", "instruction": "i", "reply": "r"})
    pa, _ = labels.export_sheets(c, tmp_path)
    s = pd.read_csv(pa, dtype=str, keep_default_na=False)
    s["label"] = [a[i] for i in s["case_id"]]
    s.to_csv(pa, index=False)
    assert labels.read_sheet(pa).sort_index().tolist() == a.sort_index().tolist()


def _filled_sheets(tmp_path: Path, n: int = 12) -> tuple[pd.Series, Path, Path]:
    ids = [f"c{i:03d}" for i in range(n)]
    judge = pd.Series(["YES" if i % 3 else "NO" for i in range(n)], index=ids)
    c = pd.DataFrame({"case_id": ids, "task": "t", "instruction": "i", "reply": "café réponse"})
    pa, pb = labels.export_sheets(c, tmp_path)
    for p in (pa, pb):
        s = pd.read_csv(p, dtype=str, keep_default_na=False)
        s["label"] = [judge[i].lower() + " " for i in s["case_id"]]  # case / spaces as typed
        s.to_csv(p, index=False)
    return judge, pa, pb


def test_agreement_with_differently_shuffled_sheets(tmp_path: Path) -> None:
    judge, pa, pb = _filled_sheets(tmp_path)
    a, b = labels.read_sheet(pa), labels.read_sheet(pb)
    assert list(a.index) != list(b.index)  # the real situation: two different orders
    res = labels.agreement(judge.sample(frac=1.0, random_state=1), a, b)
    assert res["judge_vs_consensus"]["kappa"] == pytest.approx(1.0)
    assert res["judge_vs_consensus"]["n"] == len(judge)
    assert res["excluded"]["missing_rows_A"] == 0


def test_read_sheet_accepts_excel_encodings_and_semicolons(tmp_path: Path) -> None:
    judge, pa, _ = _filled_sheets(tmp_path)
    s = pd.read_csv(pa, dtype=str, keep_default_na=False)
    variants = (("ansi", "cp1252", ","), ("bom", "utf-8-sig", ","), ("semi", "utf-8", ";"))
    for name, enc, sep in variants:
        p = tmp_path / f"{name}.csv"
        s.to_csv(p, index=False, encoding=enc, sep=sep)
        got = labels.read_sheet(p)
        assert got.sort_index().tolist() == judge.sort_index().tolist(), name


def test_read_sheet_refuses_typos_duplicates_and_unknown_ids(tmp_path: Path) -> None:
    judge, pa, pb = _filled_sheets(tmp_path)
    s = pd.read_csv(pa, dtype=str, keep_default_na=False)
    bad = s.copy()
    bad.loc[0, "label"] = "yess"
    bad.to_csv(tmp_path / "typo.csv", index=False)
    with pytest.raises(ValueError, match="yess"):
        labels.read_sheet(tmp_path / "typo.csv")
    pd.concat([s, s.head(1)]).to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(ValueError, match="duplicated"):
        labels.read_sheet(tmp_path / "dup.csv")
    a = labels.read_sheet(pa)
    with pytest.raises(ValueError, match="unknown to the judge"):
        labels.agreement(judge.drop(judge.index[0]), a, labels.read_sheet(pb))
    res = labels.agreement(judge, a.drop(a.index[0]), labels.read_sheet(pb))
    assert res["excluded"]["missing_rows_A"] == 1
