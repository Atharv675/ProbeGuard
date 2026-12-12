"""Multi-layer probe ensembles from stored per-layer linear-probe scores (Phase 3, T4).

An ensemble is the mean of per-layer z-scored log-odds (``linear.ensemble``). The z-scoring
statistics come from TaskTracker DEV rows only: dev is never used to train the probes, and val
(thresholds) and test (final evaluation) never shape the scores. Layer sets are fixed in advance:

* ``tt4``: TaskTracker's released probe layers 7, 15, 23, 31;
* ``all``: every cached layer except 0 (the embedding layer, where matched probes do not converge).

Per kind and seed, the members are the probes of that kind and seed, so the 3 seeds stay
independent. Output: scores/phi3_tt_v1/probe_<kind>_ens<name>_s<seed>.parquet (id, score).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from probeguard.evaluation import frame as fr
from probeguard.probes import linear
from probeguard.probes.train import paths


def layer_sets(cached: Sequence[int]) -> dict[str, tuple[int, ...]]:
    return {"tt4": (7, 15, 23, 31), "all": tuple(x for x in cached if x != 0)}


def build(
    score_dir: Path, ref_ids: Sequence[str], kind: str, seed: int, layers: Sequence[int]
) -> pd.DataFrame:
    """Ensemble scores for every row; z statistics from ``ref_ids`` only."""
    frames = [
        pd.read_parquet(score_dir / f"probe_{kind}_L{x}_s{seed}.parquet").set_index("id")["score"]
        for x in layers
    ]
    ids = frames[0].index
    for f in frames[1:]:
        if not f.index.equals(ids):
            raise ValueError("per-layer score files cover different rows")
    ref = np.asarray(ids.isin(list(ref_ids)))
    if not ref.any():
        raise ValueError("no reference rows for the z statistics")
    out = linear.ensemble([f.to_numpy() for f in frames], ref=ref)
    return pd.DataFrame({"id": ids, "score": out})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="probeguard.probes.ensembles")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(argv)
    processed, act, _, score_dir = paths()
    df = fr.load(processed, act)
    ref_ids = list(df[(df["source"] == "tasktracker") & (df["split"] == "dev")]["id"])
    man = json.loads((act / "cache" / "main" / "manifest.json").read_text("utf-8"))
    for name, layers in layer_sets(man["layers"]).items():
        for kind in linear.KINDS:
            for s in a.seeds:
                out = score_dir / f"probe_{kind}_ens{name}_s{s}.parquet"
                build(score_dir, ref_ids, kind, s, layers).to_parquet(out, index=False)
                print(f"[ensembles] {out.name}: layers {list(layers)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
