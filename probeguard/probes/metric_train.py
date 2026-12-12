"""Train metric-learning probes and score every cached row (Phase 3, T4). CPU, from the cache.

Layers default to TaskTracker's released probe layers (7, 15, 23, 31), fixed in advance rather
than picked on val. Outputs (under the data dir, never in git):

    probes/phi3_tt_v1/metric_<kind>_L<layer>_s<seed>.npz          weights (plain arrays)
    scores/phi3_tt_v1/metric_<kind>_L<layer>_s<seed>.parquet       id, score (drift distance)
    probes/phi3_tt_v1/metric_train_log.jsonl                       one line per probe

A (kind, layer, seed) whose score file exists is skipped, so a stopped run resumes. Test rows
are scored but no metric is computed on them here; the dev AUROC printed is a diagnostic only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch

from probeguard.evaluation import metrics as mt
from probeguard.probes import linear, metric
from probeguard.probes.train import load_rows, paths

TT_LAYERS = (7, 15, 23, 31)


def run(kinds: Sequence[str], layers: Sequence[int], seeds: Sequence[int]) -> None:
    _, _, probe_dir, score_dir = paths()
    score_dir.mkdir(parents=True, exist_ok=True)
    df, fc = load_rows()
    ids = list(df["id"])
    pos = pd.Series(np.arange(len(ids)), index=ids)
    keys = sorted(set(df["task_key"]))
    task_idx = np.array(pd.Series(np.arange(len(keys)), index=keys).loc[df["task_key"]])
    cfg = metric.MetricConfig()
    dev = linear.training_rows(df, "standard", split="dev")
    log = probe_dir / "metric_train_log.jsonl"
    print(f"[metric] torch threads {torch.get_num_threads()}", flush=True)
    for layer in layers:
        todo = [
            (k, s)
            for k in kinds
            for s in seeds
            if not (score_dir / f"metric_{k}_L{layer}_s{s}.parquet").exists()
        ]
        if not todo:
            continue
        t0 = time.monotonic()
        after = fc.after(layer, ids)
        tasks = fc.before(layer, keys)
        print(f"[metric] layer {layer}: loaded in {time.monotonic() - t0:.0f}s", flush=True)
        for k, s in todo:
            tr = linear.subsample_groups(linear.training_rows(df, k), 0.9, s)
            p = pos.loc[tr["id"]].to_numpy()
            t1 = time.monotonic()
            model, info = metric.fit(after[p], tasks, task_idx[p], tr["is_injected"], cfg, s)
            sc = metric.score(model, after, tasks, task_idx)
            metric.save(probe_dir / f"metric_{k}_L{layer}_s{s}.npz", model)
            out = score_dir / f"metric_{k}_L{layer}_s{s}.parquet"
            pd.DataFrame({"id": ids, "score": sc.astype(np.float64)}).to_parquet(
                out.with_suffix(".tmp"), index=False
            )
            out.with_suffix(".tmp").replace(out)
            info.update(kind=k, layer=layer, seed=s, seconds=round(time.monotonic() - t1, 1))
            info["dev_auroc_standard"] = mt.auroc(dev["is_injected"], sc[pos.loc[dev["id"]]])
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(info) + "\n")
            print(
                f"[metric] {k} L{layer} s{s}: {info['seconds']}s, loss "
                f"{info['history'][0]['loss']:.3f} -> {info['history'][-1]['loss']:.3f}, "
                f"dev AUROC {info['dev_auroc_standard']:.4f}",
                flush=True,
            )
        del after, tasks


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="probeguard.probes.metric_train")
    ap.add_argument("--kinds", nargs="+", default=list(linear.KINDS), choices=list(linear.KINDS))
    ap.add_argument("--layers", type=int, nargs="+", default=list(TT_LAYERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(argv)
    run(a.kinds, a.layers, a.seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
