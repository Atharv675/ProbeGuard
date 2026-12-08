"""PostToolUse hook: run `ruff format` on a Python file Claude just edited.

Reads the hook JSON from stdin. Silently does nothing if the file is not .py,
or if ruff is not installed yet (before `make setup`). Never blocks the edit.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import sys


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except (json.JSONDecodeError, ValueError):
        return 0
    path = (payload.get("tool_input") or {}).get("file_path", "")
    if not isinstance(path, str) or not path.endswith(".py"):
        return 0
    uv = shutil.which("uv")
    cmd = [uv, "run", "--no-sync", "ruff", "format", path] if uv else ["ruff", "format", path]
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        subprocess.run(cmd, check=False, capture_output=True, timeout=30)
    return 0


if __name__ == "__main__":
    sys.exit(main())
