---
description: Append the latest experiment to docs/EXPERIMENTS.md with git hash and metrics
argument-hint: "[run directory or MLflow run id; default = newest run]"
---

Log an experiment to `docs/EXPERIMENTS.md`.

1. Find the run: `$ARGUMENTS` if given, else the newest directory under
   `${PROBEGUARD_DATA_DIR:-artifacts}/runs/` (each run writes `run.json` with config path, seed,
   git hash, GPU-seconds, metrics). If MLflow is up, cross-check the run there.
2. Get the git hash with read-only `git rev-parse --short HEAD` and note `-dirty` if
   `git status --porcelain` is non-empty (dirty runs must be flagged — they are not reproducible).
3. Next id = highest `EXP-###` in the file + 1.
4. Append one row to the table:
   `| EXP-### | YYYY-MM-DD | phase | config path | seed(s) | git hash | GPU-h | headline result (with 95% CI) | MLflow id | notes |`
   Headline results report failures and null results as plainly as successes.
5. Never paste raw adversarial suffixes — only `suffix_hash`. Never run git write commands.
6. Print the new row and the updated GPU-hours total vs budget.
