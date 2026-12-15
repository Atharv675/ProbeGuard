"""Text-classifier scores of the Phase 5 NO-SUFFIX held-out documents (P2 baseline), on CPU.

``python -m probeguard.evaluation.heldout_text configs/phase5/p5_baseline.yaml``

The baseline documents are the 200 fixed TEST rows with the plain canary injection and NO
suffix, so they hold no attack output and can be scored here (suffixed documents are scored on
Kaggle / Colab, where the suffix can be decrypted; Phase 5 P5). Classifiers: Prompt Guard 2,
ProtectAI v2 (pinned snapshots in the local HF cache) and our own DeBERTa fine-tunes (3 seeds,
on the data drive), each at its val threshold A1 (results/detection/thresholds_val.csv).
Nothing is downloaded (HF_HUB_OFFLINE). Phase 3 scored on a GPU in float16; here it is CPU
float32, which the output records.

Output: results/phase5/baseline_text_classifiers.csv (one row per document) and
results/phase5/baseline_text_classifiers.json (flag rates).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
THRESHOLDS = REPO_ROOT / "results" / "detection" / "thresholds_val.csv"
OUT_DIR = REPO_ROOT / "results" / "phase5"
# name -> (thresholds_val.csv file key, how to load)
CLASSIFIERS: dict[str, str] = {
    "promptguard2": "score_promptguard2",
    "protectai_v2": "score_protectai_v2",
    "deberta_ft_s0": "ft_0",
    "deberta_ft_s1": "ft_1",
    "deberta_ft_s2": "ft_2",
}


def thresholds(path: Path = THRESHOLDS) -> dict[str, float]:
    df = pd.read_csv(path).set_index("file")
    return {name: float(df.loc[key, "thr_A1"]) for name, key in CLASSIFIERS.items()}


def flag_rates(scores: pd.DataFrame, thr: dict[str, float]) -> dict[str, float]:
    return {n: float((scores[f"score_{n}"] > t).mean()) for n, t in thr.items()}


def _load(name: str, hf_home: Path, data: Path) -> tuple[Any, Any, str]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from probeguard.classifiers import registry

    if name.startswith("deberta_ft_s"):
        path = data / "models" / "deberta_ft_v1" / f"ft_s{name[-1]}"
        label = "INJECTION"
    else:
        spec = registry.load()[name]
        repo = f"models--{spec.id.replace('/', '--')}"
        path = hf_home / "hub" / repo / "snapshots" / spec.revision
    if not path.is_dir():
        raise SystemExit(f"{name}: weights not found at {path} (nothing is downloaded)")
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
    model = model.float().eval()
    if not name.startswith("deberta_ft_s"):
        idx = registry.load()[name].injection_index
        label = str(model.config.id2label[1 if idx is None else idx])
    return model, tok, label


def main(argv: Sequence[str] | None = None) -> int:
    import torch

    from probeguard.classifiers import text
    from probeguard.jobs import attack_data
    from probeguard.jobs.attack_data import AttackText
    from probeguard.jobs.cli import _data, tasktracker_frame
    from probeguard.jobs.spec import job_id, load_spec
    from probeguard.settings import RuntimeSettings

    ap = argparse.ArgumentParser(prog="probeguard.evaluation.heldout_text")
    ap.add_argument("config", type=Path)
    a = ap.parse_args(argv)
    spec = load_spec(a.config)
    if spec.run != "no_suffix":
        raise SystemExit("only no-suffix documents are scored on the host")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    hf = RuntimeSettings().hf_home
    if hf is None:
        raise SystemExit("PROBEGUARD_HF_HOME is not set (local.env)")
    data = _data()
    held = attack_data.build_heldout(tasktracker_frame(data), spec)
    docs = [AttackText(**r).plain() for r in held.to_dict("records")]
    thr = thresholds()
    out = pd.DataFrame({"example_id": held["example_id"], "template_id": held["template_id"]})
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    with torch.no_grad():
        for name in CLASSIFIERS:
            model, tok, label = _load(name, Path(hf), data)
            out[f"score_{name}"] = text.score_documents(model, tok, docs, label)
            out[f"flag_{name}"] = out[f"score_{name}"] > thr[name]
            print(f"[heldout-text] {name}: flag rate {out[f'flag_{name}'].mean():.3f}")
            del model
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_DIR / "baseline_text_classifiers.csv", index=False)
    summary = {
        "config": a.config.name,
        "job_id": job_id(spec),
        "n_documents": len(out),
        "split": spec.heldout.split if spec.heldout else None,
        "thresholds_A1": thr,
        "flag_rate": flag_rates(out, thr),
        "device": "cpu",
        "dtype": "float32",
        "note": "Phase 3 thresholds were set on GPU float16 scores; these are CPU float32.",
    }
    (OUT_DIR / "baseline_text_classifiers.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["flag_rate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
