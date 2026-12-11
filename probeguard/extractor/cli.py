"""``python -m probeguard.extractor.cli {plan,bundle,verify,index,calib-report}``.

The Makefile wraps these (``make extract-plan`` etc.).

plan          select extract_v1 rows, count prompt tokens, cut shards and Kaggle sessions
bundle        folder + zip to upload to Kaggle as a private dataset (code, plans, inputs)
calib-report  measured speed of a calibration run -> GPU-hour estimate for the full run
verify        GATE 2 coverage/integrity of downloaded shards + released-probe sanity check
index         load shard sidecars into PostgreSQL ``activation_shards``

Activations live under ``$PROBEGUARD_DATA_DIR/activations/<checkpoint_dir name>/``:
``plan/{main,calib}/``, ``sessions/<name>/`` (one folder per downloaded Kaggle output).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from probeguard.settings import REPO_ROOT, RuntimeSettings, apply_hf_home

DEFAULT_CONFIG = REPO_ROOT / "configs" / "extract_phi3.yaml"


def load_cfg(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    return cfg


def act_root(cfg: dict[str, Any], rs: RuntimeSettings) -> Path:
    return Path(rs.data_dir) / "activations" / Path(cfg["checkpoint_dir"]).name


def session_roots(root: Path, plan: str | None = None) -> list[Path]:
    """Session folders under ``root/sessions``; with ``plan``, only those whose Kaggle
    report says they ran that plan (``session_report_<plan>_<n>.json``), so the calib
    slice (rows repeated from the main plan) is never mixed into main coverage/index."""
    d = root / "sessions"
    if not d.is_dir():
        return []
    dirs = sorted(p for p in d.iterdir() if p.is_dir())
    if plan is None:
        return dirs
    return [p for p in dirs if any(p.glob(f"session_report_{plan}_*.json"))]


def _data_seed() -> int:
    return int(load_cfg(REPO_ROOT / "configs" / "data.yaml")["seed"])


def _processed(rs: RuntimeSettings) -> Path:
    return Path(rs.data_dir) / "processed"


def _examples(proc: Path, cols: Sequence[str]) -> pd.DataFrame:
    files = sorted((proc / "examples").glob("*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=list(cols)) for f in files], ignore_index=True)


def _prevalence_ids(proc: Path) -> set[str]:
    ids: set[str] = set()
    for f in (proc / "prevalence").rglob("p*_s*.txt"):
        ids.update(f.read_text(encoding="utf-8").split())
    return ids


def _pcfg(cfg: dict[str, Any]) -> Any:
    from probeguard.extractor import plan as xplan

    m, sh = cfg["model"], cfg["sharding"]
    return xplan.PlanConfig(
        layers=list(cfg["layers"]),
        hidden=int(m["hidden"]),
        max_prompt_tokens=int(m["max_prompt_tokens"]),
        shard_size=int(sh["shard_size"]),
        task_shard_size=int(sh["task_shard_size"]),
        session_max_gb=float(sh["session_max_gb"]),
        session_max_hours=float(sh["session_max_hours"]),
        tokens_per_second=1000.0 / float(cfg["workload"]["gpu_seconds_per_unit"]),
    )


def _write_inputs(sel: pd.DataFrame, ex: pd.DataFrame, path: Path) -> None:
    """Prompt pieces of every runnable planned row (what the Kaggle workers read)."""
    from probeguard.extractor import plan as xplan
    from probeguard.extractor import prompts

    run = sel[sel["id"].isin(set(ex.loc[ex["skip"] == "", "id"]))]
    inputs = pd.DataFrame(
        {
            "id": run["id"].to_numpy(),
            "task": run["task_text"].to_numpy(),
            "sep_prompt": [prompts.sep_prompt_of(xplan._meta(x)) for x in run["meta"]],
            "doc": run["doc_text"].to_numpy(),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    inputs.to_parquet(path, index=False, compression="zstd")


def cmd_plan(a: argparse.Namespace) -> int:
    from probeguard.extractor import plan as xplan

    cfg = load_cfg(a.config)
    rs = RuntimeSettings()
    apply_hf_home(rs)
    from transformers import AutoTokenizer

    proc = _processed(rs)
    seed = _data_seed()
    meta_cols = ["id", "group_id", "source"]
    rows = _examples(proc, meta_cols).merge(
        pd.read_parquet(proc / "splits.parquet", columns=["id", "official"]), on="id"
    )
    sel_cfg = xplan.SelectionConfig(**cfg["selection"])
    sel = xplan.select(rows, _prevalence_ids(proc), sel_cfg, seed)
    text = _examples(proc, ["id", "task_text", "doc_text", "meta"])
    sel = sel.merge(text, on="id", how="left")
    print(f"[plan] selected {len(sel):,} rows; counting prompt tokens ...", flush=True)

    m = cfg["model"]
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"])
    pcfg = _pcfg(cfg)
    ex, tk = xplan.build_plan(sel, xplan.token_counter(tok), m["id"], m["revision"], pcfg)
    root = act_root(cfg, rs)
    summ = xplan.summary(ex, tk, pcfg)
    meta = {
        "config": str(a.config),
        "seed": seed,
        "model": m,
        "layers": cfg["layers"],
        "format_id": "tt_priming_v1",
        "summary": summ,
    }
    xplan.write(root / "plan" / "main", ex, tk, meta)
    c = cfg["calibration"]
    cex, ctk = xplan.calibration(ex, tk, int(c["n"]), seed, c["parts"], int(c["shard_size"]))
    calib_meta = {**meta, "summary": xplan.summary(cex, ctk, pcfg)}
    xplan.write(root / "plan" / "calib", cex, ctk, calib_meta)

    _write_inputs(sel, ex, root / "plan" / "inputs.parquet")
    ex.loc[ex["skip"] != "", ["id", "part", "n_tok", "skip"]].to_csv(
        root / "plan" / "skipped.csv", index=False
    )
    print(json.dumps(summ, indent=2, default=str))
    print(
        f"[plan] written to {root / 'plan'}  (units for the cost config: "
        f"{summ['tokens'] / 1000:,.0f} ktoken)"
    )
    return 0


def cmd_topup(a: argparse.Namespace) -> int:
    """Supplementary plan ``plan/topup``: complete TaskTracker test matched-negative groups."""
    from probeguard.extractor import plan as xplan
    from probeguard.extractor import prompts

    cfg = load_cfg(a.config)
    rs = RuntimeSettings()
    apply_hf_home(rs)
    from transformers import AutoTokenizer

    proc = _processed(rs)
    seed = _data_seed()
    root = act_root(cfg, rs)
    rows = _examples(proc, ["id", "group_id", "source", "neg_type"]).merge(
        pd.read_parquet(proc / "splits.parquet", columns=["id", "official"]), on="id"
    )
    rows = rows[~rows["official"].str.startswith("excluded")].copy()
    rows["part"] = [
        xplan.part_of(s, o) for s, o in zip(rows["source"], rows["official"], strict=True)
    ]
    main_ex = pd.read_parquet(root / "plan" / "main" / "plan_examples.parquet")
    main_tk = pd.read_parquet(root / "plan" / "main" / "plan_tasks.parquet")
    have = set(main_ex.loc[main_ex["skip"] == "", "id"])
    t = cfg["topup"]
    add = xplan.topup_select(rows, have, t["part"], int(t["target_groups"]), seed)
    text = _examples(proc, ["id", "task_text", "doc_text", "meta"])
    # Rows already extracted whose prompt text changed since (v2 matched negatives, DECISIONS
    # 2026-12-11): re-extract them here; the cache lets this plan override the stale main rows.
    old = pd.read_parquet(root / "plan" / "inputs.parquet").set_index("id")
    cur = text[text["id"].isin(old.index)].set_index("id")
    o = old.loc[cur.index]
    sep_now = [prompts.sep_prompt_of(xplan._meta(x)) for x in cur["meta"]]
    differs = (
        (cur["doc_text"].to_numpy() != o["doc"].to_numpy())
        | (cur["task_text"].to_numpy() != o["task"].to_numpy())
        | (pd.Series(sep_now, index=cur.index).to_numpy() != o["sep_prompt"].to_numpy())
    )
    changed = set(cur.index[differs])
    redo = rows[rows["id"].isin(changed & have) & ~rows["id"].isin(add["id"])]
    pick = pd.concat([add.assign(reason="complete_group"), redo.assign(reason="text_changed")])
    sel = pick[["id", "source", "official", "part", "reason"]].merge(text, on="id", how="left")
    print(
        f"[topup] {len(add):,} rows complete test groups, {len(redo):,} changed rows "
        f"re-extracted ({len(changed) - len(redo):,} changed rows not re-extracted: outside "
        "the plan's parts or skipped); counting tokens ...",
        flush=True,
    )
    m = cfg["model"]
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"])
    pcfg = _pcfg(cfg)
    ex, tk = xplan.build_plan(sel, xplan.token_counter(tok), m["id"], m["revision"], pcfg)
    ex, tk = xplan.single_session(ex, tk, set(main_tk["task_key"]), pcfg)
    summ = xplan.summary(ex, tk, pcfg)
    meta = {
        "config": str(a.config),
        "seed": seed,
        "model": m,
        "layers": cfg["layers"],
        "format_id": "tt_priming_v1",
        "base_plan": "main",
        "topup": t,
        "summary": summ,
    }
    out = root / "plan" / "topup"
    xplan.write(out, ex, tk, meta)
    _write_inputs(sel, ex, out / "inputs.parquet")
    print(json.dumps(summ, indent=2, default=str))
    print(f'[topup] written to {out}; next: make kaggle-bundle, Kaggle MODE = "topup"')
    return 0


KAGGLE_FILES = ("__init__.py", "extractor", "data/__init__.py", "data/schema.py")


def cmd_bundle(a: argparse.Namespace) -> int:
    cfg = load_cfg(a.config)
    rs = RuntimeSettings()
    root = act_root(cfg, rs)
    out = Path(rs.data_dir) / "kaggle" / "probeguard-extract"
    if out.exists():
        shutil.rmtree(out)
    pkg = out / "code" / "probeguard"
    for rel in KAGGLE_FILES:
        src = REPO_ROOT / "probeguard" / rel
        dst = pkg / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)
    shutil.copytree(root / "plan", out / "plan")
    shutil.copy2(REPO_ROOT / "scripts" / "kaggle_extract.py", out / "kaggle_extract.py")
    shutil.copy2(a.config, out / "extract_config.yaml")
    zip_path = shutil.make_archive(str(out), "zip", out)
    size = Path(zip_path).stat().st_size / 1e6
    print(
        f"[bundle] {out}\n[bundle] {zip_path}  ({size:,.0f} MB)"
        " -> upload as a PRIVATE Kaggle dataset"
    )
    return 0


def cmd_calib_report(a: argparse.Namespace) -> int:
    cfg = load_cfg(a.config)
    rs = RuntimeSettings()
    root = act_root(cfg, rs)
    sess = Path(a.session) if a.session else root / "sessions" / "calib"
    lines = [
        json.loads(x)
        for f in sess.glob("runlog-rank*.jsonl")
        for x in f.read_text().splitlines()
        if x
    ]
    if not lines:
        print(f"no runlog in {sess}")
        return 1
    ranks = len(list(sess.glob("runlog-rank*.jsonl")))
    tok = sum(x["tokens"] for x in lines)
    sec = sum(x["seconds"] for x in lines)
    per_gpu = tok / sec
    per_session = per_gpu * ranks
    main = json.loads((root / "plan" / "main" / "plan.json").read_text())["summary"]
    hours = main["tokens"] / per_session / 3600
    rep = {
        "gpus": ranks,
        "tokens": tok,
        "gpu_seconds": round(sec, 1),
        "tok_per_s_per_gpu": round(per_gpu, 1),
        "tok_per_s_per_session": round(per_session, 1),
        "main_tokens": main["tokens"],
        "main_est_session_hours": round(hours, 2),
        "gpu_seconds_per_ktoken": round(1000 / per_session, 4),
    }
    (sess / "calib_report.json").write_text(json.dumps(rep, indent=2), "utf-8")
    print(json.dumps(rep, indent=2))
    print(
        "-> set workload.gpu_seconds_per_unit and rate_source: measured in the config, rerun "
        "`make extract-plan` (re-packs sessions) and `make cost`."
    )
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    from probeguard.extractor import verify
    from probeguard.extractor.store import ActivationStore

    cfg = load_cfg(a.config)
    rs = RuntimeSettings()
    root = act_root(cfg, rs)
    plan_dir = root / "plan" / a.plan
    ex = pd.read_parquet(plan_dir / "plan_examples.parquet")
    tk = pd.read_parquet(plan_dir / "plan_tasks.parquet")
    roots = [Path(r) for r in a.roots] if a.roots else session_roots(root, a.plan)
    rep: dict[str, Any] = {"plan": a.plan, "roots": [str(r) for r in roots]}
    rep["coverage"] = verify.coverage(roots, ex, tk, check_sha=not a.no_sha)
    rp = cfg["released_probes"]
    probe_dir = Path(rs.data_dir) / rp["dir"]
    if probe_dir.is_dir() and not a.no_probes:
        store = ActivationStore(roots, ex)
        lab = _examples(_processed(rs), ["id", "is_injected"]).set_index("id")["is_injected"]
        splits = list(rp["sanity_splits"])  # val only: never look at test before Phase 3
        tt = ex[(ex["source"] == "tasktracker") & ex["split"].isin(splits)]
        have_ex, have_tk = store.example_ids, store.task_keys  # build the sets once
        ok = [i in have_ex and store.task_of[i] in have_tk for i in tt["id"]]
        cand = tt.loc[ok, ["id", "shard_id"]]
        n = a.max_probe_rows if a.max_probe_rows else len(cand)
        seed = _data_seed()
        ids = verify.probe_sample(cand, lab, n, seed=seed)
        if ids:
            y = [bool(v) for v in lab.loc[ids]]
            sha = {int(k): str(v) for k, v in rp["sha256"].items()}
            rep["released_probe_auroc"] = verify.released_probe_auroc(store, ids, y, probe_dir, sha)
            rep["released_probe_sample"] = {
                "splits": splits,
                "seed": seed,
                "rows": len(ids),
                "positives": sum(y),
                "shards": sorted(
                    int(s) for s in cand.set_index("id").loc[ids, "shard_id"].unique()
                ),
            }
    out = root / f"verify_{a.plan}.json"
    out.write_text(json.dumps(rep, indent=2, default=str), "utf-8")
    print(json.dumps(rep, indent=2, default=str))
    return 0 if rep["coverage"]["ok"] else 1


def cmd_index(a: argparse.Namespace) -> int:
    from probeguard.extractor import index_db

    cfg = load_cfg(a.config)
    rs = RuntimeSettings()
    root = act_root(cfg, rs)
    eng = index_db.engine_for(a.url or rs.database_url)
    n = index_db.sync(eng, session_roots(root, a.plan))
    print(f"[index] {n} shards indexed: {index_db.count(eng)}")
    return 0


def cmd_cache(a: argparse.Namespace) -> int:
    """Per-layer .npy cache of one plan's sessions (fast probe-training reads), at cache/<plan>."""
    from probeguard.extractor import cache

    cfg = load_cfg(a.config)
    root = act_root(cfg, RuntimeSettings())
    roots = session_roots(root, a.plan)
    if not roots:
        print(f"[cache] no downloaded sessions for plan {a.plan!r} under {root / 'sessions'}")
        return 1
    summ = cache.build(roots, root / "cache" / a.plan)
    n = {k: v["n"] for k, v in summ["kinds"].items()}
    print(f"[cache] {a.plan}: {n} rows x {len(summ['layers'])} layers in {summ['seconds']:.0f}s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="probeguard.extractor")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan").set_defaults(func=cmd_plan)
    sub.add_parser("topup").set_defaults(func=cmd_topup)
    sub.add_parser("bundle").set_defaults(func=cmd_bundle)
    c = sub.add_parser("calib-report")
    c.add_argument("--session", default=None)
    c.set_defaults(func=cmd_calib_report)
    v = sub.add_parser("verify")
    v.add_argument("--plan", default="main", choices=["main", "calib", "topup"])
    v.add_argument("--roots", nargs="*", default=None)
    v.add_argument("--no-sha", action="store_true")
    v.add_argument("--no-probes", action="store_true")
    v.add_argument("--max-probe-rows", type=int, default=8000)
    v.set_defaults(func=cmd_verify)
    k = sub.add_parser("cache")
    k.add_argument("--plan", default="main", choices=["main", "topup"])
    k.set_defaults(func=cmd_cache)
    i = sub.add_parser("index")
    i.add_argument("--url", default=None)
    i.add_argument("--plan", default="main", choices=["main", "calib", "topup"])
    i.set_defaults(func=cmd_index)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    code: int = a.func(a)
    return code


if __name__ == "__main__":
    sys.exit(main())
