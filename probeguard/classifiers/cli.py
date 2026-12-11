"""Build the Kaggle bundle for the Phase 3 classifier job (`make classifiers-bundle`)."""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from probeguard.evaluation import frame as fr
from probeguard.settings import REPO_ROOT, RuntimeSettings

CODE = (
    "__init__.py",
    "classifiers",
    "evaluation/__init__.py",
    "evaluation/metrics.py",
    "probes/__init__.py",
    "probes/linear.py",
    "data/__init__.py",
    "data/schema.py",
)
INPUT_COLS = ["id", "doc_text", "source", "split", "is_injected", "neg_type", "group_id"]


def build_inputs(data: Path) -> pd.DataFrame:
    """Every Phase 3 row (main + topup plans) with the document text and injection span."""
    act = data / "activations" / "phi3_tt_v1"
    df = fr.load(data / "processed", act, text=True)
    spans = pd.concat(
        [
            pd.read_parquet(f, columns=["id", "inj_start", "inj_end"])
            for f in sorted((data / "processed" / "examples").glob("*.parquet"))
        ],
        ignore_index=True,
    )
    out = df[INPUT_COLS].merge(spans, on="id", how="left")
    if out["inj_start"].isna().any():
        raise ValueError("missing injection spans")
    return out


def bundle(out_root: Path) -> Path:
    rs = RuntimeSettings()
    out = out_root / "probeguard-classifiers"
    if out.exists():
        shutil.rmtree(out)
    for rel in CODE:
        src = REPO_ROOT / "probeguard" / rel
        dst = out / "code" / "probeguard" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    shutil.copy2(REPO_ROOT / "configs" / "classifiers.yaml", out / "classifiers.yaml")
    shutil.copy2(REPO_ROOT / "scripts" / "kaggle_classifiers.py", out / "kaggle_classifiers.py")
    inputs = build_inputs(Path(rs.data_dir))
    inputs.to_parquet(out / "inputs.parquet", index=False, compression="zstd")
    zip_path = Path(shutil.make_archive(str(out), "zip", out))
    print(
        f"[bundle] {len(inputs):,} documents; {zip_path} ({zip_path.stat().st_size / 1e6:,.0f} MB)"
    )
    return zip_path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="probeguard.classifiers.cli")
    ap.add_argument("cmd", choices=["bundle"])
    ap.parse_args(argv)
    bundle(Path(RuntimeSettings().data_dir) / "kaggle")
    return 0


if __name__ == "__main__":
    sys.exit(main())
