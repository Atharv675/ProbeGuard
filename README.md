# ProbeGuard

Do shortcut-free activation probes resist adaptive prompt injection? This project puts probes,
text classifiers and their ensembles under attack. It is research code for a final-year project.
The full specification is in [docs/BRIEF.md](docs/BRIEF.md) and the current state is in
[docs/PROGRESS.md](docs/PROGRESS.md).

> Ethics: we attack only models running locally on our own GPUs, and we never publish raw
> adversarial suffixes. See [docs/ethics.md](docs/ethics.md).

## Setup (Phase 0)
Prerequisites: Python 3.11, [uv](https://docs.astral.sh/uv/), Node 20, Docker Desktop, GNU make.

```bash
cp .env.example .env          # then set PROBEGUARD_DATA_DIR to a folder OUTSIDE OneDrive
make setup                    # uv sync + npm ci + pre-commit install
make check                    # lint + types + unit tests
make up                       # postgres, redis, mlflow, api (:8000), dashboard (:8090)
make integration              # checks that the stack is healthy
make budget                   # GPU-hour / INR plan (fill configs/settings.yaml first)
```

Data, reproduction and dashboard instructions will be added as each phase lands.
