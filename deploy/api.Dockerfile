FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.4 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml README.md ./
COPY uv.loc[k] ./
COPY probeguard ./probeguard
COPY configs ./configs
RUN uv sync --no-dev
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "probeguard.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
