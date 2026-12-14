from __future__ import annotations

from pathlib import Path

import pytest

from probeguard import budget
from probeguard.settings import (
    DEFAULT_SETTINGS_PATH,
    REPO_ROOT,
    ResearchSettings,
    load_research_settings,
)


def _settings(**gpu: float | None) -> ResearchSettings:
    return ResearchSettings.model_validate(
        {
            "gpu": gpu,
            "models": {"primary": "m"},
            "project": {},
            "budget": {
                "contingency_fraction": 0.5,
                "phase_estimates_gpu_hours": {0: 0, 1: 10, 2: 30},
            },
        }
    )


def test_repo_settings_file_loads() -> None:
    s = load_research_settings(DEFAULT_SETTINGS_PATH)
    assert s.models.primary
    assert set(range(11)) == set(s.budget.phase_estimates_gpu_hours)
    assert len(s.project.seeds) >= 3  # BRIEF §10.4: >=3 seeds


def test_plan_without_rate_has_no_inr() -> None:
    p = budget.plan(_settings())
    assert p.subtotal_gpu_hours == 40
    assert p.total_gpu_hours == pytest.approx(60)
    assert p.total_inr is None
    assert p.fits is None


def test_plan_with_rate_and_budget() -> None:
    p = budget.plan(_settings(rate_inr_per_hour=100.0, total_budget_gpu_hours=50.0))
    assert p.total_inr == pytest.approx(6000)
    assert p.fits is False


def test_gpu_hours_logged_sums_column(tmp_path: Path) -> None:
    md = tmp_path / "EXPERIMENTS.md"
    md.write_text(
        "| ID | Date | GPU-h | Result |\n|---|---|---|---|\n"
        "| EXP-001 | d | 1.5 | x |\n| EXP-002 | d | 2.25 | y |\n| EXP-003 | d | n/a | z |\n",
        encoding="utf-8",
    )
    assert budget.gpu_hours_logged(md) == pytest.approx(3.75)


def test_gpu_hours_logged_missing_file(tmp_path: Path) -> None:
    assert budget.gpu_hours_logged(tmp_path / "nope.md") == 0.0


def test_repo_experiments_log_parses() -> None:
    assert budget.gpu_hours_logged() >= 0.0


def test_estimate_respects_hard_cap_and_flags_over_cap() -> None:
    cfg = budget.load_costed_config(REPO_ROOT / "configs" / "examples" / "smoke_cost.yaml")
    s = _settings(
        rate_inr_per_hour=3600.0, total_budget_gpu_hours=10.0, max_single_job_gpu_hours=0.01
    )
    e = budget.estimate(cfg, s, spent_gpu_hours=1.0)
    assert e.gpu_seconds == 300  # 50 * 6 = 300 == cap
    assert not e.capped
    assert e.inr == pytest.approx(300)
    assert e.remaining_before_h == pytest.approx(9.0)
    assert e.over_single_job_cap is True
    assert e.missing_settings == []


def test_estimate_with_tbd_settings_reports_missing() -> None:
    cfg = budget.load_costed_config(REPO_ROOT / "configs" / "examples" / "smoke_cost.yaml")
    e = budget.estimate(cfg, _settings())
    assert e.inr is None
    assert e.over_single_job_cap is None
    assert "rate_inr_per_hour" in e.missing_settings


def test_config_without_cap_is_rejected() -> None:
    with pytest.raises(ValueError, match="caps"):
        budget.CostedConfig.model_validate(
            {
                "name": "x",
                "phase": 5,
                "workload": {"units": 1, "gpu_seconds_per_unit": 1},
                "checkpoint_dir": "c",
            }
        )


def test_local_env_overrides_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from probeguard.settings import RuntimeSettings, apply_hf_home

    monkeypatch.delenv("HF_HOME", raising=False)
    local = tmp_path / "local.env"
    local.write_text("PROBEGUARD_DATA_DIR=X:/data\nPROBEGUARD_HF_HOME=X:/hf\n", encoding="utf-8")
    s = RuntimeSettings(_env_file=(tmp_path / "missing.env", local))  # type: ignore[call-arg]
    assert s.data_dir == Path("X:/data")
    apply_hf_home(s)
    import os

    assert os.environ["HF_HOME"] == str(Path("X:/hf"))


def test_gpu_hours_logged_reads_the_leading_number_of_annotated_cells(tmp_path: Path) -> None:
    """Phase 4 rows carry notes in the GPU-h cell; they used to be skipped (reviewer 2026-12-14)."""
    md = tmp_path / "EXPERIMENTS.md"
    md.write_text(
        "| ID | GPU-h | Notes |\n|---|---|---|\n"
        "| EXP-001 | 1.5 | plain |\n"
        "| EXP-002 | 0.159 (session wall; job compute 0.132 h) | note |\n"
        "| EXP-003 | 0 (CPU session 0.343 h) | cpu |\n"
        "| EXP-004 | - | none |\n",
        encoding="utf-8",
    )
    assert budget.gpu_hours_logged(md) == pytest.approx(1.659)
