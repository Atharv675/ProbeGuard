"""Project settings.

Two sources:
* ``configs/settings.yaml`` — research settings (GPU budget, models, seeds). Versioned in git.
* environment / ``.env`` — runtime settings (DB URLs, secrets, data dir). Never committed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, NonNegativeFloat, NonNegativeInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SETTINGS_PATH = REPO_ROOT / "configs" / "settings.yaml"


class GpuSettings(BaseModel):
    provider: str | None = None
    type: str | None = None
    weekly_quota_gpu_hours: NonNegativeFloat | None = None
    session_cap_hours: NonNegativeFloat | None = None
    kaggle_accounts: NonNegativeInt | None = None
    rate_inr_per_hour: NonNegativeFloat | None = None
    total_budget_gpu_hours: NonNegativeFloat | None = None
    total_budget_inr: NonNegativeFloat | None = None
    max_single_job_gpu_hours: NonNegativeFloat | None = None

    def missing(self) -> list[str]:
        """Names of the settings still TBD that block pricing a job."""
        required = ("rate_inr_per_hour", "total_budget_gpu_hours", "max_single_job_gpu_hours")
        return [name for name in required if getattr(self, name) is None]


class ModelSettings(BaseModel):
    primary: str
    second_family: str | None = None


class ProjectSettings(BaseModel):
    faculty_guide: str | None = None
    team: list[str] = Field(default_factory=list)
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2], min_length=1)
    data_dir_env: str = "PROBEGUARD_DATA_DIR"


class BudgetSettings(BaseModel):
    contingency_fraction: NonNegativeFloat = 0.2
    phase_estimates_gpu_hours: dict[NonNegativeInt, NonNegativeFloat]


class ResearchSettings(BaseModel):
    gpu: GpuSettings
    models: ModelSettings
    project: ProjectSettings
    budget: BudgetSettings


def load_research_settings(path: Path | str = DEFAULT_SETTINGS_PATH) -> ResearchSettings:
    with Path(path).open(encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)
    return ResearchSettings.model_validate(raw)


class RuntimeSettings(BaseSettings):
    """Runtime config from env vars prefixed ``PROBEGUARD_`` (or a git-ignored ``.env``)."""

    # .env = secrets (owned by the human, never read by tooling); local.env = non-secret machine
    # paths (data dir, HF cache). Both git-ignored; local.env wins on overlap. Real env vars win.
    model_config = SettingsConfigDict(
        env_prefix="PROBEGUARD_",
        env_file=(REPO_ROOT / ".env", REPO_ROOT / "local.env"),
        extra="ignore",
    )

    env: str = "dev"
    data_dir: Path = REPO_ROOT / "artifacts"
    hf_home: Path | None = None  # Hugging Face cache; exported as HF_HOME by apply_hf_home()
    database_url: str = "postgresql+psycopg://probeguard:probeguard@localhost:15432/probeguard"
    redis_url: str = "redis://localhost:16379/0"
    mlflow_tracking_uri: str = "http://localhost:15050"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://localhost:8090"]
    )
    # --- API security (Phase 8). The JWT secret lives only in the environment / human-owned .env.
    jwt_secret: SecretStr | None = None
    users_file: Path | None = None  # JSON with scrypt hashes (git-ignored)
    audit_log: Path | None = None  # append-only JSON lines; None = in memory only
    read_access: Literal["public", "viewer"] = "public"  # "viewer" = reads need a token too
    token_ttl_s: int = Field(default=3600, ge=60, le=86_400)
    rate_limit_per_min: int = Field(default=120, ge=1)  # every route, per client
    login_rate_limit_per_min: int = Field(default=5, ge=1)  # per client IP (brute force)
    live_detect_rate_limit_per_min: int = Field(default=20, ge=1)  # CPU-heavy live classifiers
    max_body_bytes: int = Field(default=64 * 1024, ge=1024)


def apply_hf_home(settings: RuntimeSettings) -> None:
    """Point the Hugging Face cache at ``settings.hf_home`` (call before importing HF libs)."""
    if settings.hf_home is not None:
        os.environ.setdefault("HF_HOME", str(settings.hf_home))
