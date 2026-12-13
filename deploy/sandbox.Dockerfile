# Hardened sandbox for attack code (docs/ethics.md "Execution sandbox"; DECISIONS 2026-12-12).
# The image holds ONLY dependencies. Code is mounted read-only at run time by
# scripts/sandbox_run.py, which also applies the runtime hardening (no network, read-only root
# filesystem, non-root user, cap-drop ALL, no-new-privileges, CPU / memory / pid limits).
# Base image is the local python:3.11-slim-bookworm (no pull). No `# syntax=` line on purpose:
# it would pull a BuildKit frontend image.
FROM python:3.11-slim-bookworm

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

RUN pip install "uv==0.13.9"

WORKDIR /build
COPY pyproject.toml uv.lock README.md ./
# CPU torch comes from the PyTorch CPU index pinned in pyproject / uv.lock.
RUN uv sync --frozen --no-install-project --group dev --extra data --extra ml --extra attack \
    && pip uninstall -y uv \
    && rm -rf /build /root/.cache

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin sandbox

ENV PATH=/opt/venv/bin:$PATH \
    PROBEGUARD_SANDBOX=1 \
    PROBEGUARD_DATA_DIR=/tmp/probeguard-data \
    HOME=/tmp
USER 10001
WORKDIR /work
CMD ["python", "-c", "print('use scripts/sandbox_run.py')"]
