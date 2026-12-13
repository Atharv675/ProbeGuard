"""Device choice for Kaggle jobs (probeguard.jobs.device) and the spec's device rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from probeguard.jobs import device
from probeguard.jobs.spec import AttackJobSpec, job_id, load_spec
from probeguard.suffixes import forbidden_keys

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def test_auto_falls_back_to_cpu_without_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert device.gpu_problem() == "no CUDA GPU visible"
    assert device.pick_device("auto").type == "cpu"
    assert device.pick_device("cpu").type == "cpu"
    with pytest.raises(RuntimeError, match="not usable"):
        device.pick_device("gpu")


def test_unsupported_gpu_architecture_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    """A visible GPU without kernels in this PyTorch build (e.g. P100 sm_60 vs sm_70+ wheels)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _=0: (6, 0))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80", "sm_90"])
    problem = device.gpu_problem()
    assert problem is not None
    assert "sm_60" in problem
    assert device.pick_device("auto").type == "cpu"


def test_model_dtype() -> None:
    assert device.model_dtype(torch.device("cpu")) == torch.float32
    assert device.model_dtype(torch.device("cuda:0")) == torch.float16


def test_gpu_and_cpu_smoke_configs() -> None:
    gpu = load_spec(CONFIGS / "attack_smoke.yaml")
    cpu = load_spec(CONFIGS / "attack_smoke_cpu.yaml")
    assert (gpu.device, cpu.device) == ("cuda", "cpu")
    assert cpu.model.dtype == "float32"
    assert job_id(gpu) != job_id(cpu)
    # same attack definition apart from size: goal, detector, threshold, suffix, data rule
    assert gpu.goal == cpu.goal
    assert gpu.detectors == cpu.detectors
    assert gpu.suffix_cfg == cpu.suffix_cfg
    assert cpu.data.split == "train"
    for s in (gpu, cpu):
        assert forbidden_keys(json.loads(s.model_dump_json())) == []


@pytest.mark.parametrize(("dev", "dtype"), [("cpu", "float16"), ("cuda", "float32")])
def test_device_dtype_rules(dev: str, dtype: str) -> None:
    raw = load_spec(CONFIGS / "attack_smoke.yaml").model_dump()
    raw["device"], raw["model"]["dtype"] = dev, dtype
    with pytest.raises(ValidationError, match=dev):
        AttackJobSpec.model_validate(raw)
