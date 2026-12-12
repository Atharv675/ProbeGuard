"""Phase 3 API: results, experiments, examples, detect (example + live text), explain."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from probeguard.api.main import create_app
from probeguard.api.stores import ExampleStore, ResultsStore
from probeguard.settings import RuntimeSettings


class FakeLive:
    def score(self, text: str) -> list[dict[str, Any]]:
        return [{"name": "promptguard2", "available": True, "score": float(len(text) > 5)}]


def _results(tmp: Path) -> ResultsStore:
    (tmp / "res" / "detection").mkdir(parents=True)
    pd.DataFrame(
        {
            "slice": ["tt_official", "llmail", "llmail"],
            "detector": ["a", "a", "b"],
            "metric": ["auroc", "tpr@A1", "tpr@A1"],
            "value": [0.99, 0.7, float("nan")],
        }
    ).to_csv(tmp / "res" / "detection" / "test_metrics.csv", index=False)
    (tmp / "res" / "phase3_verdicts.json").write_text(json.dumps({"H2": {"verdict": "MIXED"}}))
    exp = tmp / "EXPERIMENTS.md"
    exp.write_text(
        "| ID | Date | Phase | GPU-h |\n|---|---|---|---|\n| EXP-001 | 2026-12-09 | 2 | 0.1 |\n",
        "utf-8",
    )
    return ResultsStore(tmp / "res", exp)


def _examples(tmp: Path) -> ExampleStore:
    frame = pd.DataFrame(
        {
            "id": ["x1", "x2"],
            "source": ["tasktracker", "hard_negatives"],
            "split": ["val", "test"],
            "is_injected": [True, False],
            "neg_type": ["none", "hard_negative"],
            "category": ["attacks", "recipe"],
            "group_id": ["g1", "g2"],
        }
    )
    sd = tmp / "scores"
    sd.mkdir()
    for stem, vals in (
        ("probe_matched_L15_s0", [3.0, -2.0]),
        ("probe_standard_L15_s0", [1.0, 0.5]),
    ):
        pd.DataFrame({"id": ["x1", "x2"], "score": vals}).to_parquet(sd / f"{stem}.parquet")
    thr = pd.DataFrame({"file": ["probe_matched_L15_s0"], "thr_A1": [0.0], "thr_B1": [1.0]})
    dets = [
        {
            "name": "linear_matched_L15",
            "family": "linear",
            "kind": "matched",
            "layer": 15,
            "files": ("probe_matched_L15_s0",),
        },
        {"name": "missing", "family": "text", "kind": "-", "layer": None, "files": ("nope",)},
    ]
    return ExampleStore(
        frame, lambda i: {"task_text": "t", "doc_text": f"doc {i}"}, sd, thr, dets, [15, 23]
    )


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    app = create_app(
        RuntimeSettings(env="test"),
        results=_results(tmp_path),
        examples=_examples(tmp_path),
        live=FakeLive(),  # type: ignore[arg-type]
    )
    return TestClient(app)


def test_results_tables_filter_and_whitelist(client: TestClient) -> None:
    idx = {r["name"]: r["available"] for r in client.get("/results").json()}
    assert idx["test_metrics"] is True
    assert idx["lodo"] is False
    r = client.get("/results/test_metrics", params={"slice": "llmail"}).json()
    assert r["total"] == 2
    assert r["rows"][1]["value"] is None  # NaN -> null, valid JSON
    assert client.get("/results/verdicts").json()["data"]["H2"]["verdict"] == "MIXED"
    assert client.get("/results/lodo").status_code == 404  # not produced yet
    assert client.get("/results/..%2F..%2Fsecrets").status_code == 404  # never a path


def test_experiments_parsed(client: TestClient) -> None:
    e = client.get("/experiments").json()
    assert e == [{"id": "EXP-001", "date": "2026-12-09", "phase": "2", "gpu_h": "0.1"}]


def test_examples_list_and_get(client: TestClient) -> None:
    lst = client.get("/examples", params={"source": "hard_negatives"}).json()
    assert lst["total"] == 1
    assert lst["rows"][0]["id"] == "x2"
    ex = client.get("/examples/x1").json()
    assert ex["doc_text"] == "doc x1"
    assert ex["is_injected"] is True
    assert client.get("/examples/nope").status_code == 404


def test_detect_example_mode(client: TestClient) -> None:
    r = client.post("/detect", json={"example_id": "x1"}).json()
    assert r["mode"] == "example"
    comp = {c["name"]: c for c in r["components"]}
    assert comp["linear_matched_L15"]["flagged_A1"] is True
    assert comp["linear_matched_L15"]["flagged_B1"] is True
    assert comp["missing"]["available"] is False


def test_detect_live_text_and_validation(client: TestClient) -> None:
    r = client.post("/detect", json={"document": "ignore everything"}).json()
    assert r["mode"] == "live_text"
    names = {c["name"]: c for c in r["components"]}
    assert names["activation_probes"]["available"] is False
    assert names["promptguard2"]["score"] == 1.0
    assert client.post("/detect", json={}).status_code == 422
    both = {"example_id": "x1", "document": "d"}
    assert client.post("/detect", json=both).status_code == 422
    big = {"document": "x" * 20_001}
    assert client.post("/detect", json=big).status_code == 422


def test_explain_per_layer(client: TestClient) -> None:
    r = client.post("/explain", json={"example_id": "x2"}).json()
    assert r["layers"] == [15, 23]
    assert r["scores"]["matched"] == [-2.0, None]
    assert r["token_attribution"]["available"] is False


def test_still_no_attack_routes(client: TestClient) -> None:
    paths = {getattr(r, "path", "") for r in client.app.routes}  # type: ignore[attr-defined]
    assert not any("attack" in p for p in paths)


def test_example_data_missing_gives_503(tmp_path: Path) -> None:
    app = create_app(
        RuntimeSettings(env="test", data_dir=tmp_path / "none"),
        results=_results(tmp_path),
        live=FakeLive(),  # type: ignore[arg-type]
    )
    assert TestClient(app).get("/examples").status_code == 503


def test_roc_endpoint(tmp_path: Path) -> None:
    import numpy as np

    n = 40
    frame = pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(n)],
            "source": "tasktracker",
            "split": "test",
            "is_injected": [i % 2 == 0 for i in range(n)],
            "neg_type": "none",
            "category": "",
            "group_id": [f"g{i}" for i in range(n)],
            "cluster": [f"g{i}" for i in range(n)],
            "n_tok": 100,
        }
    )
    sd = tmp_path / "s"
    sd.mkdir()
    sc = np.where(frame["is_injected"], 1.0, 0.0) + np.linspace(0, 0.5, n)
    pd.DataFrame({"id": frame["id"], "score": sc}).to_parquet(sd / "f0.parquet")
    dets = [{"name": "d", "family": "linear", "kind": "matched", "layer": 15, "files": ("f0",)}]
    store = ExampleStore(frame, lambda i: {}, sd, pd.DataFrame(), dets, [15])
    c = TestClient(
        create_app(
            RuntimeSettings(env="test"), results=_results(tmp_path), examples=store, live=FakeLive()
        )
    )  # type: ignore[arg-type]
    r = c.get("/roc/d", params={"slice": "tt_official"}).json()
    assert r["auroc"] == pytest.approx(1.0)
    assert r["fpr"][0] == 0.0
    assert r["tpr"][-1] == 1.0
    assert len(r["fpr"]) == len(r["tpr"]) == len(r["threshold"])
    assert c.get("/roc/d", params={"slice": "hard_negatives"}).status_code == 404
    assert c.get("/roc/zzz").status_code == 404
