"""Read-only data behind the API (Phase 3, T8).

* ``ResultsStore``: the aggregated result tables under ``results/`` (whitelisted names only, never
  a path from the request) and the experiment registry in docs/EXPERIMENTS.md.
* ``ExampleStore``: example mode for the Detector Playground: one extracted example's text,
  labels and the STORED scores of every detector, with its val-set thresholds. Nothing here runs
  Phi-3 (it cannot run usefully on the laptop CPU); live text scoring is in ``live.py``.

No raw adversarial suffixes exist in Phase 3 and nothing here returns any.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RESULT_TABLES: dict[str, str] = {
    "thresholds": "detection/thresholds_val.csv",
    "test_metrics": "detection/test_metrics.csv",
    "per_layer": "detection/per_layer_test.csv",
    "comparisons": "detection/comparisons_test.csv",
    "prevalence": "detection/prevalence_test.csv",
    "lodo": "lodo/lodo_test.csv",
    "shortcut_test": "h2/shortcut_baseline_test.csv",
    "shortcut_val": "h2/shortcut_baseline_val.csv",
    "h5": "h5/llmail_test.csv",
    "reproduction_test": "reproduction/reproduction_test.csv",
    "reproduction_val": "reproduction/reproduction_val.csv",
    # Phases 5-9 (schemas in docs/RESULT_SCHEMAS.md); 404 "not produced yet" until they exist.
    "robustness_matrix": "robustness/matrix.csv",
    "asr_budget": "robustness/asr_budget.csv",
    "adv_rounds": "robustness/adv_training_rounds.csv",
    "transfer_matrix": "transfer/matrix.csv",
    "human_vs_optimised": "transfer/human_vs_optimised.csv",
    "obfuscation_tax": "h9/obfuscation_tax.csv",
    "latency": "h10/latency.csv",
}
JSON_TABLES: dict[str, str] = {
    "verdicts": "phase3_verdicts.json",
    "shortcut_cells_test": "h2/shortcut_baseline_test.json",
}
FILTERABLE = ("slice", "detector", "metric", "kind", "family", "source", "threshold", "subset")


def _clean(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, np.generic):
        return _clean(v.item())
    return v


class ResultsStore:
    def __init__(self, results_dir: Path, experiments_md: Path) -> None:
        self.dir, self.exp = Path(results_dir), Path(experiments_md)

    def available(self) -> list[dict[str, Any]]:
        out = []
        for name, rel in {**RESULT_TABLES, **JSON_TABLES}.items():
            p = self.dir / rel
            out.append({"name": name, "available": p.exists(), "file": rel})
        return out

    def table(self, name: str, filters: dict[str, str], limit: int, offset: int) -> dict[str, Any]:
        if name in JSON_TABLES:
            p = self.dir / JSON_TABLES[name]
            if not p.exists():
                raise FileNotFoundError(name)
            return {"name": name, "data": json.loads(p.read_text("utf-8"))}
        if name not in RESULT_TABLES:
            raise KeyError(name)
        p = self.dir / RESULT_TABLES[name]
        if not p.exists():
            raise FileNotFoundError(name)
        df = pd.read_csv(p)
        for col, val in filters.items():
            if col in df.columns:
                df = df[df[col].astype(str) == val]
        total = len(df)
        df = df.iloc[offset : offset + limit]
        rows = [{k: _clean(v) for k, v in r.items()} for r in df.to_dict("records")]
        return {"name": name, "total": total, "columns": list(df.columns), "rows": rows}

    def experiments(self) -> list[dict[str, Any]]:
        if not self.exp.exists():
            return []
        lines = self.exp.read_text("utf-8").splitlines()
        head = next((ln for ln in lines if ln.startswith("| ID |")), None)
        if head is None:
            return []
        cols = [_slug(c) for c in head.strip("|").split("|")]
        out = []
        for ln in lines:
            if re.match(r"^\| EXP-\d+ \|", ln):
                cells = [c.strip() for c in ln.strip().strip("|").split("|")]
                out.append(dict(zip(cols, cells + [""] * (len(cols) - len(cells)), strict=False)))
        return out


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


class ExampleStore:
    """Example mode. ``frame`` = evaluation frame (id, labels, split, task_key, ...);
    ``texts(id)`` returns task / document text; scores are read from ``score_dir``."""

    PREVIEW = 160

    def __init__(
        self,
        frame: pd.DataFrame,
        texts: Callable[[str], dict[str, str]],
        score_dir: Path,
        thresholds: pd.DataFrame,
        detectors: list[dict[str, Any]],
        layers: list[int],
    ) -> None:
        self.frame = frame.set_index("id", drop=False)
        self.texts = texts
        self.score_dir = Path(score_dir)
        self.thr = thresholds.set_index("file") if len(thresholds) else thresholds
        self.detectors = detectors
        self.layers = layers
        self._scores: dict[str, pd.Series] = {}

    def _score(self, stem: str) -> pd.Series | None:
        if stem not in self._scores:
            p = self.score_dir / f"{stem}.parquet"
            if not p.exists():
                return None
            self._scores[stem] = pd.read_parquet(p).set_index("id")["score"]
        return self._scores[stem]

    def _threshold(self, stem: str, key: str) -> float | None:
        if stem in self.thr.index and f"thr_{key}" in self.thr.columns:
            return float(self.thr.loc[stem, f"thr_{key}"])
        return None

    def listing(self, filters: dict[str, str], limit: int, offset: int) -> dict[str, Any]:
        df = self.frame
        for col in ("source", "split", "neg_type", "category"):
            if col in filters:
                df = df[df[col].astype(str) == filters[col]]
        if "is_injected" in filters:
            df = df[df["is_injected"] == (filters["is_injected"].lower() == "true")]
        total = len(df)
        page = df.iloc[offset : offset + limit]
        cols = ["id", "source", "split", "is_injected", "neg_type", "category"]
        rows = [{k: _clean(v) for k, v in r.items()} for r in page[cols].to_dict("records")]
        return {"total": total, "rows": rows}

    def get(self, ex_id: str) -> dict[str, Any]:
        if ex_id not in self.frame.index:
            raise KeyError(ex_id)
        r = self.frame.loc[ex_id]
        meta = {
            k: _clean(r[k])
            for k in ("source", "split", "is_injected", "neg_type", "category", "group_id")
            if k in r.index
        }
        return {"id": ex_id, **meta, **self.texts(ex_id)}

    def detect(self, ex_id: str) -> list[dict[str, Any]]:
        """Stored score of every detector (first seed file) and its decisions at A1 / B1."""
        if ex_id not in self.frame.index:
            raise KeyError(ex_id)
        out = []
        for d in self.detectors:
            stem = d["files"][0]
            s = self._score(stem)
            if s is None or ex_id not in s.index:
                out.append({**_public(d), "available": False})
                continue
            score = float(s.loc[ex_id])
            rec: dict[str, Any] = {**_public(d), "available": True, "score": score}
            for key in ("A1", "B1"):
                t = self._threshold(stem, key)
                rec[f"threshold_{key}"] = t
                rec[f"flagged_{key}"] = None if t is None else bool(score > t)
            out.append(rec)
        return out

    def per_layer(self, ex_id: str) -> dict[str, Any]:
        """Linear-probe log-odds at every cached layer (seed 0), both kinds: the heatmap data."""
        if ex_id not in self.frame.index:
            raise KeyError(ex_id)
        grid: dict[str, list[float | None]] = {}
        for kind in ("standard", "matched"):
            vals: list[float | None] = []
            for layer in self.layers:
                s = self._score(f"probe_{kind}_L{layer}_s0")
                vals.append(None if s is None or ex_id not in s.index else float(s.loc[ex_id]))
            grid[kind] = vals
        return {"layers": self.layers, "scores": grid, "units": "log-odds (0 = probability 0.5)"}

    ROC_SLICES = (
        "tt_official",
        "tt_clean_twin",
        "tt_lookalike",
        "tt_harmless_instr",
        "bipia",
        "llmail",
        "agentdojo",
    )

    def roc(self, detector: str, slice_name: str, max_points: int = 200) -> dict[str, Any]:
        """Test ROC curve (first seed file) of a detector on a labelled slice, downsampled.
        Shown after the one-time evaluation; nothing is tuned on it."""
        from sklearn.metrics import roc_auc_score, roc_curve

        from probeguard.evaluation import final

        if slice_name not in self.ROC_SLICES:
            raise KeyError(slice_name)
        det = next((d for d in self.detectors if d["name"] == detector), None)
        if det is None:
            raise KeyError(detector)
        s = self._score(det["files"][0])
        if s is None:
            raise FileNotFoundError(detector)
        rows = final.slices(self.frame.reset_index(drop=True), pd.Series(dtype=str)).get(slice_name)
        if rows is None or rows["is_injected"].nunique() < 2:
            raise KeyError(slice_name)
        y = rows["is_injected"].to_numpy()
        sc = s.reindex(rows["id"]).to_numpy(dtype=float)
        fpr, tpr, thr = roc_curve(y, sc)
        keep = np.unique(np.linspace(0, len(fpr) - 1, min(max_points, len(fpr))).astype(int))
        thr = np.where(np.isfinite(thr), thr, np.nan)
        return {
            "detector": detector,
            "slice": slice_name,
            "auroc": float(roc_auc_score(y, sc)),
            "n_pos": int(y.sum()),
            "n_neg": int((~y).sum()),
            "fpr": [float(v) for v in fpr[keep]],
            "tpr": [float(v) for v in tpr[keep]],
            "threshold": [_clean(float(v)) for v in thr[keep]],
            "threshold_A1": self._threshold(det["files"][0], "A1"),
            "threshold_B1": self._threshold(det["files"][0], "B1"),
        }


def _public(d: dict[str, Any]) -> dict[str, Any]:
    return {k: d[k] for k in ("name", "family", "kind", "layer")}


def load_example_store(data_dir: Path, results_dir: Path) -> ExampleStore:
    """The real store over PROBEGUARD_DATA_DIR (needs the processed data and the scores)."""
    from probeguard.evaluation import final
    from probeguard.evaluation import frame as fr

    act = data_dir / "activations" / "phi3_tt_v1"
    processed = data_dir / "processed"
    frame = fr.load(processed, act)
    thr_p = results_dir / RESULT_TABLES["thresholds"]
    thr = pd.read_csv(thr_p) if thr_p.exists() else pd.DataFrame()
    man = act / "cache" / "main" / "manifest.json"
    layers = json.loads(man.read_text("utf-8"))["layers"] if man.exists() else []
    src_of = frame.set_index("id")["source"]

    def texts(ex_id: str) -> dict[str, str]:
        f = processed / "examples" / f"{src_of.loc[ex_id]}.parquet"
        row = pd.read_parquet(f, columns=["task_text", "doc_text"], filters=[("id", "==", ex_id)])
        if row.empty:
            return {"task_text": "", "doc_text": ""}
        return {
            "task_text": str(row.iloc[0]["task_text"]),
            "doc_text": str(row.iloc[0]["doc_text"]),
        }

    dets = [
        {"name": d.name, "family": d.family, "kind": d.kind, "layer": d.layer, "files": d.files}
        for d in final.registry()
    ]
    return ExampleStore(frame, texts, data_dir / "scores" / "phi3_tt_v1", thr, dets, layers)


class JobsStore:
    """Attack-job summaries written by `make attack-import` (results/phase4/*_summary.json).

    Read-only. Suffixes are never stored in plaintext (docs/ethics.md); a viewer sees the masked
    form, an admin additionally sees the full sha256. Nothing here can launch or stop a job: jobs
    run only as Kaggle bundles.
    """

    def __init__(self, results_dir: Path) -> None:
        self.dir = results_dir

    def _load(self) -> list[dict[str, Any]]:
        out = []
        for p in sorted(self.dir.glob("phase*/*_summary.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return out

    @staticmethod
    def _row(s: dict[str, Any], admin: bool) -> dict[str, Any]:
        from probeguard.suffixes import mask

        v, sess = s.get("verify", {}), s.get("session_report", {})
        h = s.get("suffix_hash")
        row = {
            "job_id": v.get("job_id"),
            "status": v.get("status"),
            "device": sess.get("device"),
            "hardware": sess.get("hardware"),
            "sessions": v.get("sessions"),
            "steps_logged": v.get("steps_logged"),
            "last_step": v.get("last_step"),
            "gpu_seconds": v.get("gpu_seconds"),
            "gpu_hours_used": sess.get("gpu_hours_used"),
            "end_to_end_asr": s.get("end_to_end_asr"),
            "injection_rate": s.get("injection_rate"),
            "n_documents": s.get("n_documents"),
            "cost": s.get("cost"),
            "history": v.get("history"),
            "suffix": mask(h) if h else None,
        }
        if admin:
            row["suffix_hash"] = h
        return row

    def listing(self, admin: bool) -> list[dict[str, Any]]:
        return [self._row(s, admin) for s in self._load()]

    def get(self, job_id: str, admin: bool) -> dict[str, Any]:
        for s in self._load():
            if s.get("verify", {}).get("job_id") == job_id:
                return self._row(s, admin)
        raise KeyError(job_id)
