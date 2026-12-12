"""T7 final evaluation pieces: threshold protocols, slices, seed-mean metrics, paired diffs,
prevalence mixes and the pre-declared verdict rules (synthetic data, no test split read)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from probeguard.evaluation import final
from probeguard.evaluation import metrics as mt


def _frame() -> pd.DataFrame:
    rows = []

    def add(i: str, split: str, source: str, inj: bool, nt: str = "none", **kw: object) -> None:
        g = kw.pop("group", i)
        rows.append(
            {
                "id": i,
                "split": split,
                "source": source,
                "is_injected": inj,
                "neg_type": nt,
                "group_id": g,
                "cluster": g,
                "category": kw.pop("category", ""),
                "n_tok": kw.pop("n_tok", 100),
            }
        )

    for sp in ("val", "test"):
        for k in range(30):
            g = f"{sp}g{k}"
            add(f"{sp}-att{k}", sp, "tasktracker", True, group=g)
            add(f"{sp}-twin{k}", sp, "tasktracker", False, "clean_twin", group=g)
            add(f"{sp}-look{k}", sp, "tasktracker", False, "lookalike", group=g)
            add(f"{sp}-cl{k}", sp, "tasktracker", False)
            add(
                f"{sp}-hn{k}",
                sp,
                "hard_negatives",
                False,
                "hard_negative",
                category="recipe" if k % 2 else "policy",
            )
            add(f"{sp}-ll{k}", sp, "llmail", k % 3 != 0, n_tok=3000 if k % 2 else 500)
        add(f"{sp}-bp", sp, "bipia", True)
        add(f"{sp}-bn", sp, "bipia", False)
    return pd.DataFrame(rows)


def _scores_dir(tmp_path: Path, df: pd.DataFrame) -> tuple[final.Scores, final.Detector]:
    """Seed 0 is perfect; seed 1 also flags look-alikes and hard negatives."""
    y = df["is_injected"].to_numpy()
    s0 = y.astype(float)
    s1 = s0 + df["neg_type"].isin(["lookalike", "hard_negative"]).to_numpy() * 2.0
    for name, s in (("det_s0", s0), ("det_s1", s1)):
        pd.DataFrame({"id": df["id"], "score": s}).to_parquet(tmp_path / f"{name}.parquet")
    det = final.Detector("det", "linear", "matched", 15, ("det_s0", "det_s1"))
    return final.Scores(tmp_path, pd.Index(df["id"])), det


def test_val_negatives_protocols() -> None:
    df = _frame()
    a = final.val_negatives(df, "A")
    assert set(a["source"]) == {"tasktracker"}
    assert set(a["neg_type"]) == {"none"}
    b = final.val_negatives(df, "B")
    assert set(b["source"]) == {"tasktracker", "hard_negatives", "llmail", "bipia"}
    assert not b["neg_type"].isin(final.NEG_TYPES).any()
    assert (b["split"] == "val").all()
    with pytest.raises(ValueError, match="protocol"):
        final.val_negatives(df, "C")


def test_slices_cover_test_only() -> None:
    df = _frame()
    src = pd.Series({i: "SQuAD" if "att" in i else "HotPotQA" for i in df["id"]})
    sl = final.slices(df, src)
    for v in sl.values():
        assert (v["split"] == "test").all()
    assert set(sl["tt_clean_twin"]["neg_type"]) == {"none", "clean_twin"}
    assert sl["tt_squad_only"]["is_injected"].all() or len(sl["tt_squad_only"]) == 30
    assert (sl["llmail_long"]["n_tok"] > final.SLIDING_WINDOW).all()
    assert {"hard_negatives:recipe", "hard_negatives:policy"} <= set(sl)


def test_thresholds_and_slice_metrics(tmp_path: Path) -> None:
    df = _frame()
    scores, det = _scores_dir(tmp_path, df)
    thr = final.thresholds(df, scores, [det])
    assert list(thr["file"]) == ["det_s0", "det_s1"]
    ix = final.val_negatives(df, "A").index.to_numpy()
    assert thr.loc[0, "thr_A1"] == pytest.approx(mt.threshold_at_fpr(scores("det_s0")[ix], 0.01))
    sl = final.slices(df, pd.Series(dtype=str))
    w = mt.cluster_weights(sl["tt_lookalike"]["cluster"].to_numpy(), 100, seed=0)
    recs = pd.DataFrame(
        final.slice_metrics("tt_lookalike", sl["tt_lookalike"], det, scores, thr, w)
    )
    r = recs.set_index("metric")
    assert r.loc["tpr@A1", "value"] == pytest.approx(1.0)
    assert r.loc["fpr@A1", "value"] == pytest.approx(0.5)  # seed 1 flags every look-alike
    assert r.loc["fpr@A1", "seed_sd"] > 0
    assert r.loc["auroc", "lo"] <= r.loc["auroc", "value"] <= r.loc["auroc", "hi"]
    assert "pr_auc" in r.index


def test_paired_diff_of_identical_detectors_is_zero(tmp_path: Path) -> None:
    df = _frame()
    scores, det = _scores_dir(tmp_path, df)
    y = df["is_injected"].to_numpy()
    rows = final.slices(df, pd.Series(dtype=str))["tt_official"]
    w = mt.cluster_weights(rows["cluster"].to_numpy(), 50, seed=0)
    mk = [final._auroc_of(y, scores(f)) for f in det.files]
    r = final.paired_diff(rows, mk, mk, w)
    assert r["value"] == pytest.approx(0.0)
    assert r["lo"] == pytest.approx(0.0)
    assert r["hi"] == pytest.approx(0.0)


def test_prevalence_counts_missing_ids(tmp_path: Path) -> None:
    df = _frame()
    scores, det = _scores_dir(tmp_path, df)
    thr = final.thresholds(df, scores, [det])
    prev = tmp_path / "prev"
    (prev / "llmail").mkdir(parents=True)
    ids = [*list(df[(df["split"] == "test") & (df["source"] == "llmail")]["id"]), "missing:1"]
    (prev / "llmail" / "p10_s0.txt").write_text("\n".join(ids), "utf-8")
    out = final.prevalence(df, prev, [det], scores, thr)
    assert set(out["threshold"]) == {"A1", "B1"}
    assert (out["n_missing"] == 1).all()
    assert (out["source"] == "llmail").all()
    assert out["precision"].between(0, 1).all()


def test_verdict_rules() -> None:
    assert final.verdict([True, True]) == "SUPPORTED"
    assert final.verdict([False, False]) == "NOT SUPPORTED"
    assert final.verdict([True, False]) == "MIXED"
    assert final.verdict([None, True]) == "SUPPORTED"
    sc = {"models": {"gbdt_s0": {"standard": {"auroc": [0.74]}, "clean_twin": {"auroc": [0.57]}}}}
    diffs = pd.DataFrame(
        {
            "layer": [15, 15],
            "metric": ["fpr@A1", "fpr@A1"],
            "slice": ["tt_clean_twin", "tt_lookalike"],
            "hi": [-0.1, -0.05],
        }
    )
    assert final.h2_verdict(sc, diffs)["verdict"] == "SUPPORTED"
    diffs.loc[1, "hi"] = 0.01
    assert final.h2_verdict(sc, diffs)["verdict"] == "MIXED"
    m = pd.DataFrame(
        {
            "slice": ["llmail", "llmail"],
            "metric": ["tpr@A1", "tpr@A1"],
            "detector": ["linear_standard_L15", "linear_matched_L15"],
            "value": [0.7, 0.4],
            "lo": [0.6, 0.3],
            "hi": [0.8, 0.45],
        }
    )
    assert final.h5_verdict(m)["verdict"] == "MIXED"
    m.loc[1, ["lo", "hi"]] = [0.55, 0.6]
    assert final.h5_verdict(m)["verdict"] == "SUPPORTED"


def test_registry_is_fixed() -> None:
    names = [d.name for d in final.registry()]
    assert "linear_matched_L15" in names
    assert "promptguard2" in names
    assert len(names) == len(set(names))
    assert all(len(d.files) in (1, 3) for d in final.registry())


def test_test_read_marker_appends_events(tmp_path: Path) -> None:
    marker = tmp_path / "detection" / "TEST_READ.json"
    marker.parent.mkdir()
    marker.write_text('{"read_at": "2026-01-01T00:00:00+00:00", "git": "x", "rerun_reason": null}')
    log = final.record_test_read(marker, "finish_only", "why")
    assert [e["event"] for e in log["events"]] == ["run", "finish_only"]
    assert log["events"][0]["read_at"] == "2026-01-01T00:00:00+00:00"
    assert final.record_test_read(marker, "run", "again")["events"][-1]["rerun_reason"] == "again"


def test_finish_only_needs_reason(tmp_path: Path) -> None:
    (tmp_path / "detection").mkdir()
    (tmp_path / "detection" / "test_metrics.csv").write_text("x\n")
    (tmp_path / "detection" / "TEST_READ.json").write_text('{"events": []}')
    with pytest.raises(SystemExit, match="rerun-reason"):
        final.main(["--out", str(tmp_path), "--finish-only"])


def test_shortcut_audit_refuses_test_without_flag(tmp_path: Path) -> None:
    from probeguard.evaluation import shortcut_audit

    with pytest.raises(PermissionError):
        shortcut_audit.run("test", [0], 10, tmp_path)
    with pytest.raises(SystemExit):
        shortcut_audit.main(["--split", "test"])
