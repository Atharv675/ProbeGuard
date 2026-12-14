"""GPU budget accounting and pre-launch cost estimates (BRIEF §1.1 rule 5).

Phase 0 scope: a planning table per phase, a parser for GPU-hours already logged in
``docs/EXPERIMENTS.md``, and a cost estimate for an experiment config that declares its workload.
Measured seconds-per-unit rates replace the defaults from Phase 2 onwards.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, NonNegativeFloat, PositiveFloat, PositiveInt

from probeguard.settings import REPO_ROOT, ResearchSettings

EXPERIMENTS_PATH = REPO_ROOT / "docs" / "EXPERIMENTS.md"


# --------------------------------------------------------------------------- planning
@dataclass(frozen=True)
class PhaseLine:
    phase: int
    gpu_hours: float
    inr: float | None


@dataclass(frozen=True)
class BudgetPlan:
    lines: list[PhaseLine]
    subtotal_gpu_hours: float
    contingency_gpu_hours: float
    total_gpu_hours: float
    total_inr: float | None
    budget_gpu_hours: float | None

    @property
    def fits(self) -> bool | None:
        if self.budget_gpu_hours is None:
            return None
        return self.total_gpu_hours <= self.budget_gpu_hours


def plan(settings: ResearchSettings) -> BudgetPlan:
    rate = settings.gpu.rate_inr_per_hour
    lines = [
        PhaseLine(p, h, None if rate is None else h * rate)
        for p, h in sorted(settings.budget.phase_estimates_gpu_hours.items())
    ]
    subtotal = sum(line.gpu_hours for line in lines)
    contingency = subtotal * settings.budget.contingency_fraction
    total = subtotal + contingency
    return BudgetPlan(
        lines=lines,
        subtotal_gpu_hours=subtotal,
        contingency_gpu_hours=contingency,
        total_gpu_hours=total,
        total_inr=None if rate is None else total * rate,
        budget_gpu_hours=settings.gpu.total_budget_gpu_hours,
    )


# --------------------------------------------------------------------------- spent so far
_ROW = re.compile(r"^\|\s*EXP-\d+\s*\|")
_LEADING_NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)?)")


def gpu_hours_logged(path: Path = EXPERIMENTS_PATH) -> float:
    """Sum the ``GPU-h`` column of every ``| EXP-### | ...`` row in EXPERIMENTS.md.

    A cell may carry a note after the number ("0.159 (job compute 475 s; ...)"); only the leading
    number counts. Cells with no leading number are skipped."""
    if not path.exists():
        return 0.0
    lines = path.read_text(encoding="utf-8").splitlines()
    header_idx: int | None = None
    for line in lines:
        if line.strip().startswith("|") and "GPU-h" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            header_idx = cells.index("GPU-h")
            break
    if header_idx is None:
        return 0.0
    total = 0.0
    for line in lines:
        if not _ROW.match(line.strip()):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        m = _LEADING_NUMBER.match(cells[header_idx]) if header_idx < len(cells) else None
        if m:
            total += float(m.group(1))
    return total


# --------------------------------------------------------------------------- cost of one config
class Workload(BaseModel):
    """What a job will do, in units the estimator can price (e.g. examples, GCG steps)."""

    units: PositiveInt
    unit_name: str = "unit"
    gpu_seconds_per_unit: PositiveFloat
    rate_source: str = Field(default="default", pattern="^(default|measured|model)$")


class Caps(BaseModel):
    max_gpu_seconds: PositiveFloat
    max_steps: PositiveInt | None = None


class CostedConfig(BaseModel):
    """Minimal fields every launchable experiment config must carry."""

    name: str
    phase: int
    workload: Workload
    caps: Caps
    checkpoint_dir: str


@dataclass(frozen=True)
class CostEstimate:
    name: str
    gpu_seconds: float
    capped: bool
    inr: float | None
    remaining_before_h: float | None
    remaining_after_h: float | None
    over_single_job_cap: bool | None
    missing_settings: list[str]


def load_costed_config(path: Path | str) -> CostedConfig:
    with Path(path).open(encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    return CostedConfig.model_validate(raw)


def estimate(
    cfg: CostedConfig, settings: ResearchSettings, spent_gpu_hours: NonNegativeFloat = 0.0
) -> CostEstimate:
    raw_seconds = cfg.workload.units * cfg.workload.gpu_seconds_per_unit
    seconds = min(raw_seconds, cfg.caps.max_gpu_seconds)
    hours = seconds / 3600.0
    g = settings.gpu
    remaining_before = (
        None if g.total_budget_gpu_hours is None else g.total_budget_gpu_hours - spent_gpu_hours
    )
    return CostEstimate(
        name=cfg.name,
        gpu_seconds=seconds,
        capped=raw_seconds > cfg.caps.max_gpu_seconds,
        inr=None if g.rate_inr_per_hour is None else hours * g.rate_inr_per_hour,
        remaining_before_h=remaining_before,
        remaining_after_h=None if remaining_before is None else remaining_before - hours,
        over_single_job_cap=(
            None if g.max_single_job_gpu_hours is None else hours > g.max_single_job_gpu_hours
        ),
        missing_settings=g.missing(),
    )
