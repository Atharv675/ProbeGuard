"""Leave-one-dataset-out (LODO) linear probes (Phase 3, T7).

Only TaskTracker and BIPIA have training rows; LLMail, hard negatives, AgentDojo and the utility
set are never trained on, so for them "LODO" is simply held-out evaluation (DECISIONS
2026-12-08 note (d)). Real LODO therefore needs, per probe kind / layer / seed:

* ``ttbipia``: trained on TaskTracker + BIPIA train   (in-source reference for both)
* ``bipia``:   trained on BIPIA train only            (TaskTracker held out)
* TaskTracker train only = the official probes        (BIPIA held out; nothing to train)

The LODO gap of a source = AUROC(in-source probe) - AUROC(probe that never saw the source),
measured on the SAME official-test rows of that source. Same recipe as the official probes
(StandardScaler + LR, C=1.0, balanced, 90% group subsample per seed). Layers 7/15/23/31,
fixed in advance. Outputs: scores/phi3_tt_v1/lodo/probe_<kind>_L<l>_s<seed>_train-<set>.parquet
and probes/phi3_tt_v1/lodo/*.npz; existing score files are skipped (resumable).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd

from probeguard.probes import linear
from probeguard.probes.train import FIXED_C, load_rows, paths, save_probe

TRAIN_SETS: dict[str, tuple[str, ...]] = {
    "ttbipia": ("tasktracker", "bipia"),
    "bipia": ("bipia",),
}
LAYERS = (7, 15, 23, 31)


def run(layers: Sequence[int], seeds: Sequence[int]) -> None:
    _, _, probe_dir, score_dir = paths()
    out_s, out_p = score_dir / "lodo", probe_dir / "lodo"
    out_s.mkdir(parents=True, exist_ok=True)
    df, fc = load_rows()
    ids = list(df["id"])
    pos = pd.Series(np.arange(len(ids)), index=ids)
    log = out_p / "train_log.jsonl"
    out_p.mkdir(parents=True, exist_ok=True)
    for layer in layers:
        todo = [
            (k, name, s)
            for k in linear.KINDS
            for name in TRAIN_SETS
            for s in seeds
            if not (out_s / f"probe_{k}_L{layer}_s{s}_train-{name}.parquet").exists()
        ]
        if not todo:
            continue
        t0 = time.monotonic()
        x = fc.delta(layer, ids)
        print(f"[lodo] layer {layer}: loaded in {time.monotonic() - t0:.0f}s", flush=True)
        for k, name, s in todo:
            tr = linear.training_rows(df, k, sources=TRAIN_SETS[name])
            tr = linear.subsample_groups(tr, 0.9, s)
            t1 = time.monotonic()
            m = linear.fit(x[pos.loc[tr["id"]]], tr["is_injected"], FIXED_C, s)
            stem = f"probe_{k}_L{layer}_s{s}_train-{name}"
            save_probe(out_p / f"{stem}.npz", m)
            out = out_s / f"{stem}.parquet"
            pd.DataFrame({"id": ids, "score": linear.score(m, x)}).to_parquet(
                out.with_suffix(".tmp"), index=False
            )
            out.with_suffix(".tmp").replace(out)
            spec = linear.ProbeSpec(k, layer, s, FIXED_C)
            info = linear.describe(spec, m, len(tr), int(tr["is_injected"].sum()))
            info.update(train_set=name, seconds=round(time.monotonic() - t1, 1))
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(info) + "\n")
            print(
                f"[lodo] {stem}: n={len(tr):,} ({info['n_pos']:,} attacks), "
                f"{info['seconds']}s, converged={info['converged']}",
                flush=True,
            )
        del x


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="probeguard.probes.lodo")
    ap.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(argv)
    run(a.layers, a.seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
