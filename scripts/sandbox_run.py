"""Build and run the hardened attack-code sandbox (docs/ethics.md, "Execution sandbox").

    python scripts/sandbox_run.py build          # one-time image build (downloads packages)
    python scripts/sandbox_run.py test [args]    # pytest -m sandbox inside the container
    python scripts/sandbox_run.py dryrun         # rehearse kaggle_attack.py (fake /kaggle)
    python scripts/sandbox_run.py dryrun-tpu     # rehearse kaggle_judge_tpu.py (CPU stand-in)
    python scripts/sandbox_run.py dryrun-costcheck  # rehearse a pre-registered GPU check bundle
    python scripts/sandbox_run.py dryrun-colab   # rehearse the documented Colab cell
    python scripts/sandbox_run.py dryrun-phase5  # rehearse a Phase 5 bundle (held-out set)

The container gets: no network, a read-only root filesystem, a non-root user, all capabilities
dropped, no-new-privileges, the default seccomp profile, CPU / memory / pid limits, a small tmpfs
for scratch, and ONLY these repo paths mounted read-only: probeguard/, tests/, configs/,
pyproject.toml. Nothing else of the laptop is visible: no .env, local.env, .git, data drive,
HF cache or token.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IMAGE = "probeguard-sandbox:dev"
MOUNTS = ("probeguard", "tests", "configs", "pyproject.toml")
HARDENING = [
    "--rm",
    "--network", "none",
    "--read-only",
    "--cap-drop", "ALL",
    "--security-opt", "no-new-privileges",
    "--user", "10001:10001",
    "--pids-limit", "256",
    "--memory", "4g",
    "--memory-swap", "4g",
    "--cpus", "2",
    "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=1g",
    "--env", "PROBEGUARD_SANDBOX=1",
    "--env", "PYTHONDONTWRITEBYTECODE=1",
    "--workdir", "/work",
]  # fmt: skip


def run_args(command: list[str], extra: list[str] | None = None) -> list[str]:
    args = ["docker", "run", *HARDENING, *(extra or [])]
    for rel in MOUNTS:
        src = REPO / rel
        if not src.exists():
            raise SystemExit(f"missing {src}")
        args += ["--mount", f"type=bind,source={src},target=/work/{rel},readonly"]
    return [*args, IMAGE, *command]


def dryrun_mounts() -> list[str]:
    """Only the bundle and the Phi-3 tokenizer files, read-only (no secrets in either)."""
    data = Path(os.environ.get("PROBEGUARD_DATA_DIR") or _local_env("PROBEGUARD_DATA_DIR"))
    hf = Path(os.environ.get("PROBEGUARD_HF_HOME") or _local_env("PROBEGUARD_HF_HOME"))
    bundle = data / "kaggle" / "probeguard-attack"
    snaps = sorted(
        (hf / "hub" / "models--microsoft--Phi-3-mini-4k-instruct" / "snapshots").glob("*")
    )
    if not bundle.is_dir() or not snaps:
        raise SystemExit("need `make attack-bundle` and the cached Phi-3 tokenizer")
    return [
        "--mount", f"type=bind,source={bundle},target=/bundle,readonly",
        "--mount", f"type=bind,source={snaps[-1]},target=/tokenizer,readonly",
        "--tmpfs", "/kaggle/input:rw,noexec,nosuid,nodev,size=64m",
        "--tmpfs", "/kaggle/working:rw,noexec,nosuid,nodev,size=256m",
        "--env", "HF_HUB_OFFLINE=1",
        "--env", "TRANSFORMERS_OFFLINE=1",
    ]  # fmt: skip


def _local_env(key: str) -> str:
    """Non-secret machine paths from local.env (never .env)."""
    p = REPO / "local.env"
    for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
        k, _, v = line.partition("=")
        if k.strip() == key:
            return v.strip().strip('"')
    raise SystemExit(f"{key} not set (local.env)")


def build_args() -> list[str]:
    return [
        "docker", "build", "--pull=false",
        "-f", str(REPO / "deploy" / "sandbox.Dockerfile"),
        "-t", IMAGE, str(REPO),
    ]  # fmt: skip


def main(argv: list[str]) -> int:
    if shutil.which("docker") is None:
        raise SystemExit("docker is not installed")
    commands = {
        "build",
        "test",
        "dryrun",
        "dryrun-tpu",
        "dryrun-costcheck",
        "dryrun-colab",
        "dryrun-phase5",
    }
    if not argv or argv[0] not in commands:
        print(__doc__)
        return 2
    if argv[0] == "build":
        cmd = build_args()
    elif argv[0] == "dryrun":
        cmd = run_args(["python", "tests/sandbox/kaggle_rehearsal.py"], dryrun_mounts())
    elif argv[0] == "dryrun-tpu":
        cmd = run_args(["python", "tests/sandbox/tpu_rehearsal.py"], dryrun_mounts())
    elif argv[0] == "dryrun-costcheck":
        cmd = run_args(["python", "tests/sandbox/costcheck_rehearsal.py"], dryrun_mounts())
    elif argv[0] == "dryrun-phase5":
        cmd = run_args(["python", "tests/sandbox/phase5_rehearsal.py"], dryrun_mounts())
    elif argv[0] == "dryrun-colab":
        content = ["--tmpfs", "/content:rw,noexec,nosuid,nodev,size=256m"]
        cmd = run_args(["python", "tests/sandbox/colab_rehearsal.py"], dryrun_mounts() + content)
    else:
        pytest = ["python", "-m", "pytest", "-m", "sandbox", "-p", "no:cacheprovider", "-q"]
        cmd = run_args(pytest + (argv[1:] or ["tests/sandbox"]))
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
