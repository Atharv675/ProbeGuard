# ProbeGuard — single source of commands. Recipes only call uv / npm / docker so they run under
# both Windows cmd and POSIX sh. Targets that download or use a GPU need human approval.

COMPOSE := docker compose -f deploy/docker-compose.yml
CONFIG ?=
DIR ?=

.PHONY: help setup check lint format typecheck test integration dashboard-check e2e \
        up down api dashboard budget cost data data-raw data-check models-local extract extract-plan extract-topup kaggle-bundle \
        extract-calib-report extract-check extract-cache extract-index classifiers-bundle probes probes-metric probes-ensembles probes-lodo eval-phase3 shortcut-audit sandbox-build sandbox-test sandbox-dryrun sandbox-dryrun-tpu sandbox-dryrun-costcheck sandbox-dryrun-colab sandbox-dryrun-phase5 attack-cost phase5-configs p5-baseline-text p5-baseline-table attack-bundle attack-import judge-sheets judge-kappa release-check load-test baselines attack defend eval \
        reproduce figures

help:
	@echo "setup check test integration dashboard-check e2e up down api dashboard budget cost"
	@echo "data       rebuild processed datasets + splits from raw (deterministic, seed in configs/data.yaml)"
	@echo "data-check GATE 1 checks on the built data (leakage, groups, templates, coverage)"
	@echo "data-raw   fetch third-party code + regenerate TaskTracker (DOWNLOADS: needs approval)"
	@echo "extract    extract-plan + kaggle-bundle (then run scripts/kaggle_extract.py on Kaggle)"
	@echo "extract-calib-report / extract-check [PLAN=calib] / extract-index   after downloading shards"
	@echo "later phases: probes baselines attack defend eval reproduce figures"

# ---- environment (DOWNLOADS: needs approval) ---------------------------------------------------
setup:
	uv sync --group dev --extra data --extra ml --extra db --extra attack
	npm --prefix dashboard ci
	-uv run pre-commit install
	@echo "(pre-commit hooks install only after you run git init - rerun make setup then)"

# ---- quality -----------------------------------------------------------------------------------
check: lint typecheck
	uv run pytest -m "not integration and not gpu and not data and not sandbox" -q

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

test:
	uv run pytest -m "not integration and not gpu and not data and not sandbox" --cov --cov-report=term-missing

integration:
	uv run pytest -m integration -q

dashboard-check:
	npm --prefix dashboard run typecheck
	npm --prefix dashboard run build

e2e:
	npm --prefix dashboard run e2e

# ---- services ----------------------------------------------------------------------------------
up:
	$(COMPOSE) up -d --build --wait

down:
	$(COMPOSE) down

api:
	uv run uvicorn probeguard.api.main:app --reload --port 8000

dashboard:
	npm --prefix dashboard run dev

# ---- budget ------------------------------------------------------------------------------------
budget:
	uv run probeguard budget

cost:
	uv run probeguard cost --config $(CONFIG)

# ---- later phases (placeholders until built) ---------------------------------------------------
data:
	uv run python -X utf8 -m probeguard.data.build --config configs/data.yaml $(if $(SOURCES),--sources $(SOURCES))

data-check:
	uv run pytest -m data tests/data -q

data-raw:
	uv run python scripts/download_third_party.py
	uv run python -X utf8 -m probeguard.data.tasktracker_regen

# ---- Phase 2: activation extraction (GPU work runs on Kaggle: scripts/kaggle_extract.py) --------
EXTRACT := uv run python -X utf8 -m probeguard.extractor.cli

models-local:
	uv run python -X utf8 -m probeguard.classifiers.registry --where local

extract: extract-plan kaggle-bundle

extract-plan:
	$(EXTRACT) plan

kaggle-bundle:
	$(EXTRACT) bundle

extract-topup:
	$(EXTRACT) topup

extract-calib-report:
	$(EXTRACT) calib-report

extract-check:
	$(EXTRACT) verify --plan $(if $(PLAN),$(PLAN),main)

extract-cache:
	$(EXTRACT) cache --plan $(if $(PLAN),$(PLAN),main)

extract-index:
	$(EXTRACT) index

classifiers-bundle:
	uv run python -X utf8 -m probeguard.classifiers.cli bundle

probes:
	uv run python -X utf8 -m probeguard.probes.train

probes-metric:
	uv run python -X utf8 -m probeguard.probes.metric_train

probes-ensembles:
	uv run python -X utf8 -m probeguard.probes.ensembles

probes-lodo:
	uv run python -X utf8 -m probeguard.probes.lodo

eval-phase3:
	uv run python -X utf8 -m probeguard.evaluation.final

shortcut-audit:
	uv run python -X utf8 -m probeguard.evaluation.shortcut_audit --split val

# Hardened sandbox for attack code (docs/ethics.md). sandbox-build downloads packages into the
# image (approved 2026-12-12); sandbox-test runs pytest -m sandbox with no network, read-only.
sandbox-build:
	uv run python scripts/sandbox_run.py build

sandbox-test:
	uv run python scripts/sandbox_run.py test

sandbox-dryrun:
	uv run python scripts/sandbox_run.py dryrun

sandbox-dryrun-tpu:
	uv run python scripts/sandbox_run.py dryrun-tpu

# Rehearse the cost-model check bundle (make attack-bundle CONFIG=configs/attack_costcheck.yaml).
sandbox-dryrun-costcheck:
	uv run python scripts/sandbox_run.py dryrun-costcheck

# Rehearse the Colab attack launcher (scripts/colab_attack.py) with the current bundle.
sandbox-dryrun-colab:
	uv run python scripts/sandbox_run.py dryrun-colab

# Phase 5 bundle (baseline or GCG run with a held-out set): spec = config, no-GPU stop, scaled
# CPU copy with held-out rows, rerun changes nothing (tests/sandbox/phase5_rehearsal.py)
sandbox-dryrun-phase5:
	uv run python scripts/sandbox_run.py dryrun-phase5

# Predicted s/step of an attack config from the fitted cost model (configs/cost_model.yaml).
attack-cost:
	uv run python -X utf8 -m probeguard.jobs.cost_model $(CONFIG)

# Phase 5 configs (configs/phase5/*.yaml) from the pre-registration, thresholds_val.csv and the
# cost model (needs the data drive and the cached tokenizer; no GPU, no download)
phase5-configs:
	uv run python -X utf8 -m probeguard.jobs.phase5

# P2: text-classifier scores of the no-suffix held-out documents (CPU, cached weights only)
p5-baseline-text:
	uv run python -X utf8 -m probeguard.evaluation.heldout_text configs/phase5/p5_baseline.yaml

# P2: baseline table with bootstrap CIs from the imported held-out rows (+ EXP-020 classifiers)
p5-baseline-table:
	uv run python -X utf8 -m probeguard.evaluation.phase5_tables baseline D:/probeguard-data/attacks/p5_baseline/attack/p5-baseline-fff721cf

# Phase 4 Kaggle job runner (DECISIONS 2026-12-12). attack-bundle -> upload the zip as a PRIVATE
# Kaggle dataset, run scripts/kaggle_attack.py there (MODE smoke / judge), download, then import.
JOBS := uv run python -X utf8 -m probeguard.jobs.cli
attack-bundle:
	$(JOBS) bundle $(if $(CONFIG),--config $(CONFIG),)

attack-import:
	$(JOBS) import --dir $(DIR)

judge-sheets:
	$(JOBS) sheets --dir $(DIR)

judge-kappa:
	$(JOBS) kappa

baselines attack defend eval reproduce figures:
	uv run probeguard future $@

# Phase 10: nothing secret or heavy in the public repo (reads git, never writes it).
release-check:
	uv run python -m probeguard.release

# Phase 8: API load test against a LOCAL API (start it with a raised rate limit; see the script).
load-test:
	uv run python scripts/load_test.py --path /health --requests 2000 --concurrency 16
