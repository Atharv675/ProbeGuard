"""Pick the compute device for a Kaggle job (any working GPU, else CPU).

Kaggle sometimes queues GPU sessions for a long time (the T4 queue held the Phase 4 smoke run for
a day, 2026-12-12/13). The runner therefore works on whatever the notebook has:

* ``auto``: the first CUDA GPU if PyTorch can really run kernels on it, otherwise the CPU;
* ``gpu``: a working GPU or an error (never a silent CPU fallback);
* ``cpu``: always the CPU (Kaggle CPU sessions do not queue and use no GPU quota).

"Really run" matters: a GPU can be visible while the installed PyTorch build has no kernels for
its architecture (e.g. an older P100, compute capability 6.0, with a build compiled for sm_70+).
``torch.cuda.is_available()`` is then True but the first kernel fails, so we test one.
"""

from __future__ import annotations

import os
from typing import Literal

import torch

Accel = Literal["auto", "gpu", "cpu"]


def gpu_problem() -> str | None:
    """None if cuda:0 can run a small fp16 matmul with this PyTorch build, else the reason."""
    if not torch.cuda.is_available():
        return "no CUDA GPU visible"
    major, minor = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    if (
        archs
        and f"sm_{major}{minor}" not in archs
        and not any(
            a.startswith("compute_") and int(a.split("_")[1]) <= major * 10 + minor for a in archs
        )
    ):
        return f"PyTorch build has no kernels for sm_{major}{minor} (built for {archs})"
    try:
        x = torch.ones(64, 64, device="cuda:0", dtype=torch.float16)
        float((x @ x).sum().item())
    except RuntimeError as e:  # e.g. "no kernel image is available for execution on the device"
        return f"test kernel failed: {e}"
    return None


def pick_device(accel: Accel = "auto") -> torch.device:
    if accel == "cpu":
        return _cpu()
    problem = gpu_problem()
    if problem is None:
        return torch.device("cuda:0")
    if accel == "gpu":
        raise RuntimeError(f"ACCEL='gpu' but the GPU is not usable: {problem}")
    print(f"[device] GPU not usable ({problem}); running on CPU")
    return _cpu()


def _cpu() -> torch.device:
    torch.set_num_threads(os.cpu_count() or 1)
    return torch.device("cpu")


def model_dtype(device: torch.device) -> torch.dtype:
    """float16 on GPU (T4 and P100 have no fast bfloat16); float32 on CPU, where float16 matmuls
    are slow or unsupported and bfloat16 is emulated on CPUs without AVX512-BF16/AMX."""
    return torch.float16 if device.type == "cuda" else torch.float32
