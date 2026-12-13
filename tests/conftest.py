"""Attack tests (tests/sandbox) are collected ONLY inside the hardened sandbox container."""

import os

collect_ignore_glob = [] if os.environ.get("PROBEGUARD_SANDBOX") == "1" else ["sandbox/*"]
