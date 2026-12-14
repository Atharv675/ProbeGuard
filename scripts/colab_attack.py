"""ProbeGuard attack job on Google Colab (smoke / check jobs; GPU only).

Allowed since 2026-12-14 by the human's decision (docs/ethics.md, Execution sandbox amendment;
DECISIONS 2026-12-14 Colab attack runs). Colab is a remote, throw-away Google container, like a
Kaggle session. Nothing runs on the laptop, and the attack hits ONLY the local copy of Phi-3
inside the runtime.

Steps (the human):
1. Runtime -> Disconnect and delete runtime (start clean), then Runtime -> Change runtime type
   -> T4 GPU -> Save -> Connect.
2. Key icon (Secrets, left bar) -> Add new secret: name PROBEGUARD_SUFFIX_KEY, value = your
   suffix key; switch "Notebook access" ON.
3. Folder icon (Files, left bar) -> Upload -> probeguard-attack.zip (from `make attack-bundle`).
   It must land in /content as /content/probeguard-attack.zip (wait for the upload to finish).
4. Paste the cell between the two marker lines into ONE code cell (nothing else, no edits) and
   run it. Do not ask Gemini to "fix" or edit it.

--- cell ---
import runpy, shutil, zipfile
shutil.rmtree("/content/pg_input", ignore_errors=True)
zipfile.ZipFile("/content/probeguard-attack.zip").extractall("/content/pg_input/probeguard-attack")
runpy.run_path("/content/pg_input/probeguard-attack/colab_attack.py", run_name="__main__")
--- end cell ---

5. When the log ends with "DONE", refresh the Files panel and download
   /content/probeguard-attack-output.zip (three dots -> Download). Unzip it into
   D:/probeguard-data/attacks/ and send the path to Claude for `make attack-import`.

If the run crashes but the runtime is still connected, run the same cell again: the job folder
in /content/pg_working is kept, so the job resumes from its last checkpoint. If Colab deletes the
runtime, it starts again from step 1 (the run is short).
"""

import os
import runpy
import shutil
from pathlib import Path

# A Colab attack run needs the T4. "gpu" stops with an error if PyTorch cannot use a GPU; it
# never falls back to the CPU.
ACCEL = "gpu"
INPUT, WORK = Path("/content/pg_input"), Path("/content/pg_working")
OUT_ZIP = Path("/content/probeguard-attack-output")

found = sorted(INPUT.rglob("kaggle_attack.py"))
if len(found) != 1:
    raise SystemExit(f"expected exactly one kaggle_attack.py under {INPUT}, found {found}")
if "PROBEGUARD_INPUT_ROOT" not in found[0].read_text(encoding="utf-8"):
    raise SystemExit("this bundle is too old for Colab: rebuild it with `make attack-bundle`")

ENV = {
    "PROBEGUARD_KAGGLE_MODE": "smoke",
    "PROBEGUARD_KAGGLE_ACCEL": ACCEL,
    "PROBEGUARD_INPUT_ROOT": str(INPUT),
    "PROBEGUARD_WORK_ROOT": str(WORK),
    "PROBEGUARD_SECRETS": "colab",
}
os.environ.update(ENV)
try:
    runpy.run_path(str(found[0]), run_name="__main__")
finally:
    for k in ENV:
        os.environ.pop(k, None)

if not (WORK / "attack" / "report.json").exists():
    raise SystemExit("no report.json: the job did not finish (see the log above)")
zip_path = shutil.make_archive(str(OUT_ZIP), "zip", WORK, "attack")
print(f"DONE: download {zip_path} (Files panel -> refresh -> three dots -> Download)")
