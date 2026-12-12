"""T5: our standard (TaskTracker-style) linear probes vs TaskTracker's published Phi-3 numbers.

Reference: Abdelnabi et al., "Get my drift? Catching LLM Task Drift with Activation Deltas",
SaTML 2025, arXiv 2406.00799v6 (06 Mar 2025), Table II: ROC AUC of linear probes, Phi-3 3.8B,
"on the test data (with balanced classes)". Their test set: SQuAD dev + HotpotQA text blocks,
31,134 clean vs 31,134 poisoned (Code Alpaca, BeaverTails, Do-Not-Answer, PAIR and adaptive
jailbreaks). Our official test is their regenerated test (all 31,134 clean, 16,005 attacks in
extract_v1 + top-up). AUROC does not depend on class balance, so the subsample changes only the
CI width, not the expected value.

Rows: TaskTracker attacks vs natural clean (neg_type == "none"), exactly what the paper scores.
Also reported per text corpus (protocol note (a), DECISIONS 2026-12-08), because "which corpus"
alone is a shortcut: val clean is 86% HotpotQA and val attacks 100% SQuAD; in test EVERY clean
row is HotpotQA and 95% of attacks are SQuAD, so only HotpotQA-only has both classes there. A
corpus subset with one class is skipped.

TEST is read only through ``allow_test=True``, which the final evaluation (T7) passes once.
TaskTracker's released probes are scored on VAL only (configs/extract_phi3.yaml:
``released_probes.sanity_splits``). The metric probes are not compared: the paper reports them
per layer RANGE (Table IV), ours are per layer.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from probeguard.evaluation import frame as fr
from probeguard.evaluation import metrics as mt

PAPER = "arXiv 2406.00799v6 Table II (Phi-3 3.8B, linear probes, test ROC AUC)"
PAPER_AUROC: dict[int, float] = {0: 0.724, 7: 0.997, 15: 0.993, 23: 0.998, 31: 0.996}
SUBSETS = ("all", "squad_only", "hotpot_only")
CORPUS = {"squad_only": "squad", "hotpot_only": "hotpot"}


def text_source(processed: Path) -> pd.Series:
    """id -> 'SQuAD' / 'HotPotQA' (TaskTracker rows only), from the processed ``meta`` field."""
    d = pd.read_parquet(processed / "examples" / "tasktracker.parquet", columns=["id", "meta"])
    src = [
        json.loads(m).get("text_data_src", "") if isinstance(m, str) and m else ""
        for m in d["meta"]
    ]
    return pd.Series(src, index=d["id"], name="text_src")


def eval_rows(
    df: pd.DataFrame, split: str, subset: str, text_src: pd.Series, allow_test: bool = False
) -> pd.DataFrame:
    if split == "test" and not allow_test:
        raise PermissionError("test is read only by the final evaluation (T7): allow_test=True")
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}")
    r = df[(df["source"] == "tasktracker") & (df["split"] == split) & (df["neg_type"] == "none")]
    if subset in CORPUS:
        src = r["id"].map(text_src).astype("string").fillna("").str.lower()
        r = r[src.eq(CORPUS[subset]).to_numpy()]
    if r["is_injected"].nunique() < 2:
        raise ValueError(f"{split}/{subset}: need both classes")
    return r


def auroc_ci(
    rows: pd.DataFrame, score: pd.Series, n_boot: int, seed: int = 0
) -> tuple[float, float, float]:
    y = rows["is_injected"].to_numpy()
    s = score.loc[rows["id"]].to_numpy(dtype=np.float64)
    return mt.bootstrap_ci(
        lambda ix: mt.auroc(y[ix], s[ix]), len(y), rows["cluster"].to_numpy(), n_boot, seed
    )


def table(
    df: pd.DataFrame,
    load_score: Callable[[int, int], pd.Series],
    text_src: pd.Series,
    split: str,
    seeds: Sequence[int] = (0, 1, 2),
    layers: Sequence[int] = tuple(PAPER_AUROC),
    n_boot: int = 1000,
    released: Callable[[int, pd.DataFrame], pd.Series] | None = None,
    allow_test: bool = False,
) -> pd.DataFrame:
    """One row per (subset, layer): paper AUROC, ours per seed with cluster-bootstrap 95% CI,
    the mean over seeds and its gap to the paper; optionally TaskTracker's released probe."""
    out: list[dict[str, Any]] = []
    for subset in SUBSETS:
        try:
            rows = eval_rows(df, split, subset, text_src, allow_test)
        except ValueError:
            if subset == "all":
                raise
            continue  # a corpus with one class only (test: every clean row is HotpotQA)
        for layer in layers:
            rec: dict[str, Any] = {
                "split": split,
                "subset": subset,
                "layer": layer,
                "n_pos": int(rows["is_injected"].sum()),
                "n_neg": int((~rows["is_injected"]).sum()),
                "paper_auroc": PAPER_AUROC.get(layer, float("nan")),
            }
            pts = []
            for s in seeds:
                p, lo, hi = auroc_ci(rows, load_score(layer, s), n_boot)
                rec.update({f"ours_s{s}": p, f"ours_s{s}_lo": lo, f"ours_s{s}_hi": hi})
                pts.append(p)
            rec["ours_mean"] = float(np.mean(pts))
            rec["gap_vs_paper"] = rec["ours_mean"] - rec["paper_auroc"]
            if released is not None:
                p, lo, hi = auroc_ci(rows, released(layer, rows), n_boot)
                rec.update(released=p, released_lo=lo, released_hi=hi)
            out.append(rec)
    return pd.DataFrame(out)


def _released_scorer(data_dir: Path, act: Path, df: pd.DataFrame) -> Callable[..., pd.Series]:
    import yaml

    from probeguard.extractor import verify
    from probeguard.extractor.cache import FeatureCache

    cfg = yaml.safe_load(Path("configs/extract_phi3.yaml").read_text("utf-8"))["released_probes"]
    sha = {int(k): str(v) for k, v in cfg["sha256"].items()}
    chunks = [act / "cache" / c for c in ("main", "topup") if (act / "cache" / c).is_dir()]
    fc = FeatureCache(chunks, dict(zip(df["id"], df["task_key"], strict=True)))

    def score(layer: int, rows: pd.DataFrame) -> pd.Series:
        if set(rows["split"]) - set(cfg["sanity_splits"]):
            raise PermissionError("released probes run only on sanity_splits (val)")
        probe = verify.load_released_probe(data_dir / cfg["dir"], layer, sha)
        x = fc.delta(layer, list(rows["id"]))
        return pd.Series(probe.predict_proba(x)[:, 1], index=rows["id"])

    return score


def main(argv: Sequence[str] | None = None) -> int:
    from probeguard.probes.train import paths
    from probeguard.settings import RuntimeSettings

    ap = argparse.ArgumentParser(prog="probeguard.evaluation.reproduction")
    ap.add_argument("--split", default="val", choices=["val"])  # test: only via T7
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("results/reproduction"))
    a = ap.parse_args(argv)
    processed, act, _, scores = paths()
    df = fr.load(processed, act)

    def load_score(layer: int, seed: int) -> pd.Series:
        f = scores / f"probe_standard_L{layer}_s{seed}.parquet"
        return pd.read_parquet(f).set_index("id")["score"]

    rel = _released_scorer(Path(RuntimeSettings().data_dir), act, df)
    t = table(df, load_score, text_source(processed), a.split, n_boot=a.n_boot, released=rel)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"reproduction_{a.split}.csv"
    t.to_csv(path, index=False, float_format="%.4f")
    cols = ["subset", "layer", "n_pos", "n_neg", "paper_auroc", "ours_mean", "gap_vs_paper"]
    cols += ["ours_s0_lo", "ours_s0_hi", "released"]
    print(t[cols].round(4).to_string(index=False))
    print(f"[reproduction] wrote {path} (reference: {PAPER})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
