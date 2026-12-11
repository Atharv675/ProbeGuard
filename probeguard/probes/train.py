"""Train standard + matched-negative per-layer probes and score every cached row (Phase 3, T4).

Runs on the CPU from the per-layer cache (``make extract-cache``). For each layer the deltas of
all usable rows are loaded once; C is chosen on TaskTracker DEV (template-disjoint from train) at
one reference layer, seed 0, then fixed. Outputs (outside the repo, under the data dir):

    probes/phi3_tt_v1/<kind>_L<layer>_s<seed>.npz       weights as plain arrays (no pickle):
                                                         scaler mean/scale, coef, intercept
    scores/phi3_tt_v1/probe_<kind>_L<layer>_s<seed>.parquet   id, score (log-odds) for every row
    probes/phi3_tt_v1/train_log.jsonl                    one line per fitted probe

Every (kind, layer, seed) is skipped when its score file exists, so a stopped run resumes.
Test rows are scored here but no metric is computed on them (T7 does that, once).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from probeguard.evaluation import frame as fr
from probeguard.evaluation import metrics as mt
from probeguard.extractor.cache import FeatureCache
from probeguard.probes import linear
from probeguard.settings import RuntimeSettings

C_GRID = (0.001, 0.01, 0.1, 1.0)  # dev diagnostic only, NOT used to choose C
# C is fixed in advance: TaskTracker trains `LogisticRegression()` (sklearn default C=1.0), and
# our dev split is saturated (AUROC ~1.000 for every C, also vs matched negatives and on unseen
# tasks), so a dev search would be a tie-break (DECISIONS 2026-12-11).
FIXED_C = 1.0
REF_LAYER = 15


def paths() -> tuple[Path, Path, Path, Path]:
    data = Path(RuntimeSettings().data_dir)
    act = data / "activations" / "phi3_tt_v1"
    return data / "processed", act, data / "probes" / "phi3_tt_v1", data / "scores" / "phi3_tt_v1"


def load_rows() -> tuple[pd.DataFrame, FeatureCache]:
    processed, act, _, _ = paths()
    df = fr.load(processed, act)
    chunks = [
        act / "cache" / p
        for p in ("main", "topup")
        if (act / "cache" / p / "manifest.json").exists()
    ]
    if not chunks:
        raise FileNotFoundError("no activation cache: run `make extract-cache` first")
    fc = FeatureCache(chunks, dict(zip(df["id"], df["task_key"], strict=True)))
    usable = df[fc.has(list(df["id"]))].reset_index(drop=True)
    print(
        f"[probes] {len(usable):,} of {len(df):,} planned rows have cached activations "
        f"({len(chunks)} chunk(s))"
    )
    return usable, fc


def save_probe(path: Path, model: Any) -> None:
    sc, lr = model[0], model[-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        mean=sc.mean_.astype(np.float32),
        scale=sc.scale_.astype(np.float32),
        coef=lr.coef_[0].astype(np.float32),
        intercept=np.float32(lr.intercept_[0]),
    )


def choose_c(
    df: pd.DataFrame, x: np.ndarray, pos: pd.Series, kind: str
) -> tuple[float, dict[str, float]]:
    tr = linear.subsample_groups(linear.training_rows(df, kind), 0.9, seed=0)
    dev = linear.training_rows(df, kind, split="dev")
    res = {}
    for c in C_GRID:
        m = linear.fit(x[pos.loc[tr["id"]]], tr["is_injected"], c, seed=0)
        res[str(c)] = mt.auroc(dev["is_injected"], linear.score(m, x[pos.loc[dev["id"]]]))
    best = max(C_GRID, key=lambda c: res[str(c)])
    return best, res


def run(kinds: Sequence[str], layers: Sequence[int], seeds: Sequence[int]) -> None:
    _, _, probe_dir, score_dir = paths()
    score_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)
    df, fc = load_rows()
    ids = list(df["id"])
    pos = pd.Series(np.arange(len(ids)), index=ids)
    sel_path = probe_dir / "c_selection.json"
    chosen: dict[str, Any] = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    log = probe_dir / "train_log.jsonl"
    order = (
        [REF_LAYER, *[layer for layer in layers if layer != REF_LAYER]]
        if REF_LAYER in layers
        else list(layers)
    )
    for layer in order:
        todo = [
            (k, s)
            for k in kinds
            for s in seeds
            if not (score_dir / f"probe_{k}_L{layer}_s{s}.parquet").exists()
        ]
        missing_c = [k for k in kinds if k not in chosen]
        if not todo and not (missing_c and layer == REF_LAYER):
            continue
        t0 = time.monotonic()
        x = fc.delta(layer, ids)
        print(
            f"[probes] layer {layer}: loaded {x.shape} in {time.monotonic() - t0:.0f}s", flush=True
        )
        for k in missing_c:
            if layer != REF_LAYER:
                raise RuntimeError(f"C for {k} must be chosen at layer {REF_LAYER} first")
            dev_best, res = choose_c(df, x, pos, k)
            chosen[k] = {
                "C": FIXED_C,
                "rule": "fixed in advance: TaskTracker LogisticRegression() default C=1.0",
                "dev_auroc_by_C_diagnostic": res,
                "dev_argmax_C_not_used": dev_best,
                "layer": REF_LAYER,
            }
            sel_path.write_text(json.dumps(chosen, indent=2), "utf-8")
            print(
                f"[probes] {k}: C={FIXED_C} fixed (dev AUROC by C, diagnostic: {res})", flush=True
            )
        for k, s in todo:
            spec = linear.ProbeSpec(k, layer, s, float(chosen[k]["C"]))
            tr = linear.subsample_groups(linear.training_rows(df, k), spec.subsample, s)
            t1 = time.monotonic()
            m = linear.fit(x[pos.loc[tr["id"]]], tr["is_injected"], spec.c, s)
            sc = linear.score(m, x)
            save_probe(probe_dir / f"{k}_L{layer}_s{s}.npz", m)
            out = score_dir / f"probe_{k}_L{layer}_s{s}.parquet"
            pd.DataFrame({"id": ids, "score": sc}).to_parquet(out.with_suffix(".tmp"), index=False)
            out.with_suffix(".tmp").replace(out)
            info = linear.describe(spec, m, len(tr), int(tr["is_injected"].sum()))
            info["seconds"] = round(time.monotonic() - t1, 1)
            dev = linear.training_rows(df, "standard", split="dev")
            info["dev_auroc_standard"] = mt.auroc(dev["is_injected"], sc[pos.loc[dev["id"]]])
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(info) + "\n")
            print(
                f"[probes] {k} L{layer} s{s}: {info['seconds']}s, converged={info['converged']}, "
                f"dev AUROC {info['dev_auroc_standard']:.4f}",
                flush=True,
            )
        del x


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="probeguard.probes.train")
    ap.add_argument("--kinds", nargs="+", default=list(linear.KINDS), choices=list(linear.KINDS))
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(argv)
    _, act, _, _ = paths()
    layers = a.layers
    if layers is None:
        man = json.loads((act / "cache" / "main" / "manifest.json").read_text("utf-8"))
        layers = list(man["layers"])
    run(a.kinds, layers, a.seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
