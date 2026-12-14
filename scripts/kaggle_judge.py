"""ProbeGuard Phase 4 JUDGE on Kaggle (GPU or CPU). Runs ONLY the judge, never the smoke attack.

Notebook settings: Accelerator = GPU T4 x2 (or None for a CPU run, then set ACCEL = "cpu" below),
Internet = On (to download Phi-3 and Qwen2.5-7B-Instruct at pinned revisions), Input = the PRIVATE
dataset made from probeguard-attack.zip. No secrets are needed.

The notebook needs ONE cell, nothing else:

    import runpy
    from pathlib import Path
    runpy.run_path(str(next(Path("/kaggle/input").rglob("kaggle_judge.py"))), run_name="__main__")

Then Save Version -> Save & Run All (Commit). The first log line must read
"settings: MODE=judge, ACCEL=gpu". It runs the bundled kaggle_attack.py with MODE="judge": Phi-3
replies for the 200 judge cases, then Qwen verdicts, saved after every batch to
/kaggle/working/judge. If it ends with NOT FINISHED, add this notebook's output as an extra
input and run again: it continues where it stopped.
"""

import os
import runpy
from pathlib import Path

# "gpu" = GPU T4 x2 (stops with an error if there is no GPU); "cpu" = Accelerator None
ACCEL = "gpu"

if ACCEL not in ("gpu", "cpu"):
    raise SystemExit(f'ACCEL must be "gpu" or "cpu", not {ACCEL!r}')
found = sorted(Path("/kaggle/input").rglob("kaggle_attack.py"))
if len(found) != 1:
    raise SystemExit(f"expected exactly one kaggle_attack.py under /kaggle/input, found {found}")
if "PROBEGUARD_KAGGLE_MODE" not in found[0].read_text(encoding="utf-8"):
    raise SystemExit("this dataset holds an older bundle: upload the new probeguard-attack.zip")

os.environ["PROBEGUARD_KAGGLE_MODE"] = "judge"
os.environ["PROBEGUARD_KAGGLE_ACCEL"] = ACCEL
try:
    runpy.run_path(str(found[0]), run_name="__main__")
finally:  # do not leak the settings into later cells of the same notebook
    os.environ.pop("PROBEGUARD_KAGGLE_MODE", None)
    os.environ.pop("PROBEGUARD_KAGGLE_ACCEL", None)
