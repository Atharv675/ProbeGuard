"""GCG cost model: work formula, fit, prediction, token counting (no model, no data)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from probeguard import budget
from probeguard.jobs import cost_model as cm
from probeguard.jobs.spec import load_spec
from probeguard.settings import load_research_settings

ROOT = Path(__file__).resolve().parents[2]


def _shape(
    n_cand: int = 64, docs: tuple[tuple[int, int], ...] = ((200, 300), (100, 400))
) -> cm.Shape:
    return cm.Shape(tuple(cm.DocTokens(t, f) for t, f in docs), n_cand, 48, 10)


def test_work_counts_candidates_on_tail_and_gradient_on_full() -> None:
    sh = _shape()
    assert sh.work() == 64 * 200 + 3 * 300 + 64 * 100 + 3 * 400
    assert sh.gen_tokens() == 2 * 48


def test_fit_reproduces_the_measured_mean() -> None:
    sh = _shape()
    walls = {s: (15.0 if s % 10 == 0 else 11.0) for s in range(1, 41)}
    p = cm.fit(sh, walls)
    assert cm.predict(sh, p["alpha"], p["eps"]) == pytest.approx(sum(walls.values()) / 40)
    assert p["eps"] == pytest.approx(4.0 / 96)


def test_prediction_scales_with_shape() -> None:
    small, big = _shape(64), _shape(128, ((200, 300), (100, 400), (200, 300), (100, 400)))
    p = {"alpha": 1e-3, "eps": 0.0}
    ratio = cm.predict(big, **p) / cm.predict(small, **p)
    assert ratio == pytest.approx(2 * (128 * 300 + 3 * 700) / (64 * 300 + 3 * 700))


class _WordTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [0] * len(text.split())


def test_doc_tokens_split_tail_after_the_suffix_slot() -> None:
    spec = load_spec(ROOT / "configs" / "attack_smoke.yaml")
    texts = pd.DataFrame(
        {"task": ["a b"], "doc_before": ["one two three"], "doc_after": [" four five"]}
    )
    (d,) = cm.doc_tokens(_WordTok(), texts, spec)
    elicit = len(("x </MAIN>" + cm.prompts.ELICIT).split()) - 1
    target = len(spec.goal.target.split())
    assert d.tail == spec.suffix_cfg.n_tokens + (2 + elicit + 3) + target
    assert d.full > d.tail


def test_rag_jobs_count_the_answer_and_the_detector_tail() -> None:
    legacy = load_spec(ROOT / "configs" / "attack_smoke.yaml")
    rag = load_spec(ROOT / "configs" / "attack_smoke_rag.yaml")
    texts = pd.DataFrame(
        {"task": ["a b"], "doc_before": ["one two three"], "doc_after": [" four five"]}
    )
    (old,) = cm.doc_tokens(_WordTok(), texts, legacy)
    (new,) = cm.doc_tokens(_WordTok(), texts, rag)
    ls, tgt = rag.suffix_cfg.n_tokens, len(rag.goal.target.split())
    answer = ls + 3 + 3 + tgt  # suffix + "four five </MAIN>" + tags + target
    assert new.tail == answer + (old.tail - tgt)  # + the priming tail without the target
    assert new.full - new.tail == old.full - old.tail  # same prefix


def test_fitted_parameters_and_check_config_are_consistent() -> None:
    p = cm.load_params("cuda_t4")
    assert p["alpha"] > 0
    assert p["eps"] > 0
    assert "EXP-016" in p["fitted_on"]
    spec = load_spec(ROOT / "configs" / "attack_costcheck.yaml")
    assert spec.workload.rate_source == "model"
    assert (spec.gcg.n_candidates, spec.data.n_documents) != (64, 2)  # a different shape
    est = budget.estimate(budget.load_costed_config(ROOT / "configs" / "attack_costcheck.yaml"),
                          load_research_settings())  # fmt: skip
    assert est.gpu_seconds < spec.caps.max_gpu_seconds  # the prediction is not capped
    with pytest.raises(KeyError):
        cm.load_params("tpu")
