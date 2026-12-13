"""API load test (BRIEF Phase 8): p50 / p95 latency and throughput under concurrent requests.

    uv run python scripts/load_test.py --url http://127.0.0.1:8010 --path /health \
        --requests 2000 --concurrency 16 --out results/phase8/load_health.json

Start the API first with the rate limit raised for the test only, e.g.
    PROBEGUARD_RATE_LIMIT_PER_MIN=1000000 uv run uvicorn probeguard.api.main:app --port 8010
(this laptop's port 8000 is held by Splunk). Only local addresses are allowed: this tool never
load-tests a third-party service. POST bodies come from --json. The final Phase 8 run targets
/detect with the best Phase 6 defense; until then it measures the API overhead itself.
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

LOCAL = {"127.0.0.1", "localhost", "::1"}


def percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = max(0, min(len(s) - 1, round(q * (len(s) - 1))))
    return s[k]


def run(url: str, path: str, n: int, conc: int, body: dict | None, token: str | None) -> dict:
    lat: list[float] = []
    codes: dict[int, int] = {}
    errors = 0
    lock = threading.Lock()
    counter = iter(range(n))
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    def worker() -> None:
        nonlocal errors
        with httpx.Client(base_url=url, timeout=30.0, headers=headers) as c:
            while True:
                with lock:
                    if next(counter, None) is None:
                        return
                t0 = time.perf_counter()
                try:
                    r = c.post(path, json=body) if body is not None else c.get(path)
                    dt = (time.perf_counter() - t0) * 1000
                    with lock:
                        lat.append(dt)
                        codes[r.status_code] = codes.get(r.status_code, 0) + 1
                except httpx.HTTPError:
                    with lock:
                        errors += 1

    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(conc)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    return {
        "url": url, "path": path, "method": "POST" if body is not None else "GET",
        "requests": n, "concurrency": conc, "wall_s": round(wall, 2),
        "throughput_rps": round(len(lat) / wall, 1) if wall else None,
        "p50_ms": round(percentile(lat, 0.5), 2) if lat else None,
        "p95_ms": round(percentile(lat, 0.95), 2) if lat else None,
        "p99_ms": round(percentile(lat, 0.99), 2) if lat else None,
        "mean_ms": round(statistics.fmean(lat), 2) if lat else None,
        "status_codes": {str(k): v for k, v in sorted(codes.items())},
        "transport_errors": errors,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--path", default="/health")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--json", help="JSON body: makes the request a POST")
    ap.add_argument("--token-env", help="name of an env var holding a JWT (never pass the token)")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    host = urlparse(a.url).hostname or ""
    if host not in LOCAL:
        raise SystemExit(f"refusing non-local target {host!r}: load tests run on our own API only")
    import os

    token = os.environ.get(a.token_env) if a.token_env else None
    res = run(a.url, a.path, a.requests, a.concurrency, json.loads(a.json) if a.json else None,
              token)  # fmt: skip
    print(json.dumps(res, indent=2))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
