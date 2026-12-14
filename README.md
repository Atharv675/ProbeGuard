# ProbeGuard

**Do shortcut-free activation probes resist adaptive prompt injection?**
ProbeGuard is a final-year research project. It builds prompt-injection detectors for retrieval-
augmented (RAG) question answering and summarisation. It then attacks them with adaptive attackers
who know how the detector works, and builds and re-attacks defenses. Everything runs on local
open models: nothing is ever sent to a third-party AI service.

- Full specification: [docs/BRIEF.md](docs/BRIEF.md)
- Current state and next step: [docs/PROGRESS.md](docs/PROGRESS.md)
- Results so far: [results/SUMMARY.md](results/SUMMARY.md)

> **Ethics in one paragraph.** We attack only models running on our own compute (Kaggle notebooks, or
> Google Colab since 2026-12-14).
> Attack code is unit-tested only inside a hardened, offline Docker sandbox. Raw optimised suffixes
> are never published. They are stored encrypted, shown masked, and identified by hash. The public
> API has no attack endpoints. See [docs/ethics.md](docs/ethics.md),
> [docs/threat_model.md](docs/threat_model.md) and [docs/responsible_release.md](docs/responsible_release.md).

---

## 1. The idea in plain words

A RAG assistant pastes a retrieved document into the model's prompt. If an attacker controls that
document, they can hide an instruction in it ("ignore the question and output this link"). This is
*indirect prompt injection*.

Two kinds of detector try to catch it:

1. **Text classifiers** read the document, for example Prompt Guard 2, ProtectAI DeBERTa, or our own
   fine-tune.
2. **Activation probes** read the model's *hidden state* instead. They take the difference between
   the state before and after the document (TaskTracker, Abdelnabi et al. 2025). If the document
   changed what the model is about to do, the difference moves, and a linear probe can see it.

Earlier work showed two problems:
- Standard probes learn **shortcuts** (position, length, formatting).
- Probes can be **broken** by optimised suffixes (GCG).

Our questions:
- Do probes trained *without* shortcuts (on **matched negatives**: clean twins, format look-alikes,
  harmless instructions) resist an adaptive attacker?
- Can a mixed defense (probe + text classifier + perplexity filter, random layers, adversarial
  training) make attacks much more expensive at ≤ 1% false positives?

The project has two parts:

| Part | Question | Phases |
|---|---|---|
| **1. Break** | Can probes and text classifiers be broken at three attacker-knowledge levels (black-box, grey-box, white-box)? At what compute cost, and what "obfuscation tax" does evasion impose? | 5 |
| **2. Defend** | Can a defense stay robust when the attacker adapts to it? Every defense is re-attacked by an attack built against it | 6–7 |

Ten pre-registered hypotheses (H1–H10) each end as SUPPORTED / NOT SUPPORTED / MIXED, with 95%
CIs (BRIEF section 2.5).

## 2. Status

| Phase | What | State |
|---|---|---|
| 0 | Bootstrap, tooling, ethics, budget | done |
| 1 | Data foundation (TaskTracker, LLMail-Inject, BIPIA, AgentDojo text, hard and matched negatives, splits) | done |
| 2 | Activation extraction (Phi-3-mini, 17 layers, Kaggle T4) | done |
| 3 | Baseline detectors and shortcut audit; H2 and H5 answered | done (GATE 3 PASS) |
| 4 | Attack infrastructure and success judge | **in progress**: smoke runs and judge run done; judge unvalidated (kappa 0.65), headline results use string goals; GATE 4 failed on an unsound success metric, fixed (RAG answer + canary-echo guard; strict match from Phase 5); fixed-metric smoke run EXP-019 (Colab T4) and cost checks EXP-017 (−11.2%) / EXP-019 (−5.3%) pass; **GATE 4 re-run PASS 3/3** |
| 5 | Part 1: break | planned. Evaluation code (`probeguard/evaluation/attack_metrics.py`) is ready |
| 6–7 | Part 2: defend, then adaptive re-attack | planned |
| 8 | Dashboard II and hardened API | started early: API hardening, pages 6/7/9, load-test tool done |
| 9 | Second model family and transfer | planned |
| 10 | Reproducibility, write-up, responsible release | started early: limitations / release drafts, release check done |

GPU budget: 450 GPU-h planned on Kaggle (the INR rate is 0 on Kaggle); about 15 GPU-h spent so
far. `make budget` prints the plan.

## 3. Repository map

```
probeguard/            Python package
  data/                dataset builders, matched negatives, splits (official, held-out, LODO, prevalence)
  extractor/           TaskTracker prompt format, hidden-state hooks, float16 shards, prefill reuse
  probes/              standard / matched-negative / metric probes, ensembles, shortcut baseline
  classifiers/         Prompt Guard 2, ProtectAI v2, own DeBERTa, GPT-2 perplexity
  evaluation/          metrics + bootstrap CIs, Phase 3 runner, attack metrics (ASR, budgets, obfuscation tax)
  attacks/             multi-objective GCG (imports ONLY inside the sandbox, on Kaggle or on Colab)
  jobs/                job spec, state machine, checkpoints, resumable runner, Kaggle bundle / import
  judge/               regex + LLM judge, label sheets + kappa, static-shape decoder (TPU)
  api/                 FastAPI app, security (JWT, roles, rate limits, audit log), stores
  suffixes.py          AES-256-GCM suffix vault, hashing, masking, plaintext scanner
  release.py           release check (no secrets / weights / data / suffixes in git)
  settings.py, budget.py, cli.py, isolation.py
dashboard/             React 18 + TypeScript + Vite + TanStack Query + ECharts (+ Playwright e2e)
configs/               settings.yaml (budget, models) + one YAML per experiment
scripts/               Kaggle scripts (extract, classifiers, attack, TPU judge), sandbox runner, load test
deploy/                docker-compose stack + hardened sandbox Dockerfile
results/               result CSVs per hypothesis + SUMMARY.md
tests/                 unit/ (host), sandbox/ (inside Docker only), integration/ (stack)
docs/                  BRIEF, PROGRESS, DECISIONS, EXPERIMENTS, LEARNING_NOTES, DATA_CARDS, BUDGET,
                       ethics, threat_model, limitations, responsible_release, RESULT_SCHEMAS
third_party/           licences / pinned upstream code (TaskTracker, BIPIA, AgentDojo)
```

## 4. Setup

### Prerequisites
Python 3.11+, [uv](https://docs.astral.sh/uv/), Node 20, Docker Desktop, GNU make, and git. Windows
11 works; the Makefile calls only `uv run …` and `npm …`.

### Storage
Large artefacts go under `PROBEGUARD_DATA_DIR`: datasets, activations (tens of GB), checkpoints,
scores and encrypted suffixes. **Keep it outside OneDrive** (sync chokes on large caches); we use
an external drive. Non-secret machine paths go in `local.env`; secrets go only in `.env`. Both are
git-ignored.

```bash
# local.env (non-secret)
PROBEGUARD_DATA_DIR=D:/probeguard-data
PROBEGUARD_HF_HOME=D:/hf-cache
```

### Install and check
```bash
cp .env.example .env     # then edit: secrets only, never commit
make setup               # uv sync + npm ci + pre-commit (downloads packages)
make check               # ruff lint + format check + mypy --strict + unit tests
make dashboard-check     # TypeScript type check + Vite build
make e2e                 # Playwright tests against a mocked API
make release-check       # nothing secret or heavy would be published
```

### Local stack
```bash
make up                  # postgres :15432, redis :16379, mlflow :15050, api :8000, dashboard :8090
make integration         # stack health checks
make down
```
Running pieces on their own: `make api` (uvicorn) and `make dashboard` (Vite dev server, :5173).

## 5. The pipeline, phase by phase

| Step | Command | Runs on | Output |
|---|---|---|---|
| Raw data (needs approval) | `make data-raw` | laptop | `$DATA/raw` (hash-verified) |
| Build datasets + splits | `make data`, `make data-check` | laptop CPU, about 25 min | `$DATA/processed` (623,913 rows, deterministic) |
| Extraction plan + bundle | `make extract-plan`, `make kaggle-bundle` | laptop | Kaggle dataset zip |
| Activation extraction | `scripts/kaggle_extract.py` | Kaggle GPU | float16 shards → `make extract-check`, `make extract-cache` |
| Text-classifier scores | `make classifiers-bundle` + Kaggle | Kaggle GPU | `$DATA/scores` |
| Probes | `make probes`, `probes-metric`, `probes-ensembles`, `probes-lodo` | laptop CPU | probe weights + scores |
| Phase 3 evaluation (reads test ONCE) | `make eval-phase3` | laptop CPU | `results/detection`, `h2`, `h5`, `lodo`, … |
| Attack bundle | `make attack-bundle` | laptop | `$DATA/kaggle/probeguard-attack.zip` |
| Attack smoke / judge | `scripts/kaggle_attack.py`, `scripts/colab_attack.py`, `scripts/kaggle_judge_tpu.py` | Kaggle (GPU, CPU or TPU) or Google Colab (T4) | job folders, judge files |
| Import a job | `make attack-import DIR=…` | laptop | verification + Postgres rows + `results/phase4/` |
| Judge label sheets / kappa | `make judge-sheets DIR=…`, `make judge-kappa` | laptop | blind sheets, `results/phase4/judge_kappa.json` |
| GPU cost before any launch | `make cost CONFIG=configs/….yaml` | laptop | GPU-seconds, INR, remaining budget |

### Running on Kaggle
1. Commit first (the bundle's `manifest.json` records the commit and whether the tree was
   dirty), then `make attack-bundle` (default smoke jobs) or
   `make attack-bundle CONFIG=configs/attack_smoke_rag.yaml` (one pre-registered GPU job), and
   upload the zip as a **private** Kaggle dataset (New Version on every rebuild; keep only the
   latest version attached).
2. New notebook: Internet ON; attach the dataset; for the smoke attack add the secret
   `PROBEGUARD_SUFFIX_KEY`. The human generates it once with
   `uv run python -m probeguard.suffixes keygen`; it is never stored in the repo.
3. Notebook cell:
   - **Judge on GPU T4 x2 or CPU** (no secret needed): ONE cell, nothing else, no edits:
     ```python
     import runpy
     from pathlib import Path

     runpy.run_path(str(next(Path("/kaggle/input").rglob("kaggle_judge.py"))), run_name="__main__")
     ```
     `scripts/kaggle_judge.py` runs `kaggle_attack.py` in judge mode with `ACCEL = "gpu"` (it stops
     with an error if there is no GPU; for Accelerator None change that one line to `"cpu"`). The
     first log line must read `settings: MODE=judge, ...`.
   - **Smoke attack** (needs the secret): ONE cell that runs the bundled script unchanged
     (`MODE = "smoke"`, `ACCEL = "auto"`: a GPU only if PyTorch can really run on it, otherwise
     the bundle's CPU job, if it has one):
     ```python
     import runpy
     from pathlib import Path

     runpy.run_path(str(next(Path("/kaggle/input").rglob("kaggle_attack.py"))), run_name="__main__")
     ```
     Never switch modes by find-and-replace in the notebook: the description text at the top of
     the file contains the same words.
   - `scripts/kaggle_judge_tpu.py`: judge on **TPU v5e-8** (PyTorch/XLA SPMD, 8-way tensor
     parallel). A pre-flight first prints what the TPU image provides, and the script stops safely
     if PyTorch/XLA is missing.
4. Long runs: "Save Version → Save & Run All". If a judge run stops at the time limit, attach its
   output as an extra input and run again (on TPU, GPU or CPU). It continues where it stopped.
5. Download the output to `$DATA/attacks/…` and import it (table above).

### Sandbox (attack code on the laptop)
Attack code never runs on the host. `probeguard.attacks` refuses to import outside the sandbox,
Kaggle or Colab. Unit tests for it run in a container with no network, a read-only filesystem, a non-root
user, all capabilities dropped, no-new-privileges, CPU/memory/pid limits, and no data drive or
secrets mounted:
```bash
make sandbox-build       # once (downloads the image's packages)
make sandbox-test        # pytest -m sandbox inside the container
make sandbox-dryrun      # rehearses kaggle_attack.py end to end with tiny random models
make sandbox-dryrun-tpu  # rehearses kaggle_judge_tpu.py (CPU stand-in) incl. resume and hand-over
make sandbox-dryrun-costcheck  # rehearses a pre-registered GPU bundle (spec = its config file)
make sandbox-dryrun-colab      # rehearses the exact Colab cell of scripts/colab_attack.py
```
Run `make sandbox-test` after every change to `probeguard/jobs/spec.py` or `probeguard/attacks`.

## 6. Dashboard (9 pages)

`make dashboard` (dev), or the `dashboard` service in `make up`. The global selectors (model,
defense, split, probe type) live in the URL so every view can be shared. Every chart exports PNG
and CSV.

| # | Page | Content | State |
|---|---|---|---|
| 1 | Overview | Break vs Defend scoreboard, H1–H10 tracker | Phase 5+ |
| 2 | Shortcut Audit | No-model baseline, matched-negative false alarms, position × length heatmap, LODO | live |
| 3 | Detector Playground | Score an example or free text; per-layer scores | live |
| 4 | Detection Quality | ROC, TPR at 1% / 0.1% FPR, threshold and prevalence sliders, hard negatives | live |
| 5 | Attack Lab | Job monitoring (admin) | Phase 5 |
| 6 | Robustness Matrix | Attack × defense ASR with CIs, worst case, ASR-vs-budget, D3 rounds | built; fills from Phase 5 |
| 7 | Transfer & Obfuscation Tax | Transfer matrices, human vs optimised, H9 table | built; fills from Phase 5 |
| 8 | Activation Explorer | PCA of activation deltas | Phase 5 |
| 9 | Cost & Experiments | Latency (H10), attack jobs (masked), experiment registry + compare, export centre | built |

Result table formats for pages 6, 7 and 9: [docs/RESULT_SCHEMAS.md](docs/RESULT_SCHEMAS.md).

## 7. API and security

FastAPI (`probeguard/api`). Read endpoints: `/results`, `/results/{name}`, `/experiments`,
`/examples`, `/detect`, `/explain`, `/roc/{detector}`, `/jobs`. Auth: `POST /auth/login`,
`/auth/me`. Admin: `/admin/audit`, `/admin/jobs/{id}/suffix` (always answers "not available":
plaintext suffixes are never on the server).

Hardening, all from the Python standard library (no extra dependencies):
- **JWT HS256.** The `alg` must match exactly. Secret: `PROBEGUARD_JWT_SECRET`, at least 32 bytes,
  in `.env` only.
- **Passwords.** Scrypt hashes in a git-ignored users file. Add a user with
  `uv run python -m probeguard.api.security add-user <name> <admin|viewer> <users.json>`.
- **Roles.** Viewers see suffixes masked; admins see their sha256. `PROBEGUARD_READ_ACCESS=viewer`
  makes every read need a token (use it for any non-local deployment).
- **Rate limits** per client: all routes 120/min, login 5/min, live classifiers 20/min. 429 with
  `Retry-After`.
- **Body size limit** of 64 KB, counted in real bytes (chunked uploads too).
- **Other:** CORS allow-list (never `*`), security headers, no `/docs` in prod.
- **Audit log** (`PROBEGUARD_AUDIT_LOG`): logins, failures, denied admin access, admin views. It
  refuses password, token and suffix fields.
- **Load test:** `scripts/load_test.py`, local targets only.

## 8. Results and reproducibility

- `results/SUMMARY.md`: hypothesis tracker with numbers and CIs. So far H2 is **SUPPORTED** and H5
  is **SUPPORTED by the pre-declared rule, with a serious caveat**.
- Every experiment is in `docs/EXPERIMENTS.md` (config, git hash, seeds, GPU-hours, headline).
- Test splits are read once, by one command (`make eval-phase3`), and every read is logged in
  `results/detection/TEST_READ.json`. Thresholds come from validation only.
- CIs: cluster bootstrap (matched groups, LLMail near-duplicate clusters), paired across detectors.
  Attack budgets that are never reached are reported as censored lower bounds.
- `make reproduce` (Phase 10) will regenerate every table and figure from cached activations and
  stored attack results.

## 9. Working rules (summary)

- **One phase at a time**, each ending at a gate the human approves.
- **Ask before** new dependencies, any download, GPU jobs over the cap, or any change to a
  hypothesis, metric or split.
- **The human does all git actions** (commit, push, branch, tag). Never commit secrets, weights,
  datasets, activations or suffixes; `make release-check` enforces this.
- **Honest reporting:** failures and null results are reported; nothing is tuned on test; no seed
  cherry-picking.
- **Records:** decisions go in `docs/DECISIONS.md`, experiments in `docs/EXPERIMENTS.md`, and
  plain-English explanations in `docs/LEARNING_NOTES.md`.

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `make up`: API "ports are not available … 8000" | Another program holds port 8000 (on the dev laptop: Splunk). Run `PG_API_PORT=8010 make up` (the dashboard reaches the API inside the docker network, so only the host port changes), or stop that program |
| Kaggle: `ModuleNotFoundError: probeguard.jobs.device` | The notebook uses an old dataset version. Upload a New Version, then "Check for updates" on the input |
| Kaggle T4 session queued for hours | Use `ACCEL="auto"` on a CPU session (smoke) or the TPU judge script |
| Very slow reads from the external drive | Use the per-layer cache (`make extract-cache`); the drive must stay connected and the laptop awake |
| `HF_HOME not set` in the sandbox dry run | Set `PROBEGUARD_HF_HOME` in `local.env` |
| Git Bash rewrites `/health` into `C:/…` | `export MSYS_NO_PATHCONV=1` before passing URL paths |

## 11. Licences and data

Each dataset and model licence is recorded in [docs/DATA_CARDS.md](docs/DATA_CARDS.md). Datasets
are rebuilt from their sources and not re-hosted. Prompt Guard 2 is gated under the Llama licence.
LLMail-Inject is a public research dataset; no attempt is made to de-anonymise it.
