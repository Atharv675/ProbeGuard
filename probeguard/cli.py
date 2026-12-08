"""ProbeGuard CLI. The Makefile calls this so every target works on Windows and Linux."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from probeguard import budget
from probeguard.settings import load_research_settings

# Makefile targets that exist now but are built in later phases.
FUTURE_TARGETS: dict[str, int] = {
    "data": 1,
    "extract": 2,
    "probes": 3,
    "baselines": 3,
    "attack": 5,
    "defend": 6,
    "eval": 3,
    "reproduce": 10,
    "figures": 10,
}


def _fmt_inr(v: float | None) -> str:
    return "TBD" if v is None else f"INR {v:,.0f}"


def cmd_budget(_: argparse.Namespace) -> int:
    s = load_research_settings()
    p = budget.plan(s)
    spent = budget.gpu_hours_logged()
    print(f"GPU type: {s.gpu.type or 'TBD'}   rate: {_fmt_inr(s.gpu.rate_inr_per_hour)}/h")
    print(f"{'Phase':>5}  {'GPU-h':>8}  {'INR':>12}")
    for line in p.lines:
        print(f"{line.phase:>5}  {line.gpu_hours:>8.1f}  {_fmt_inr(line.inr):>12}")
    print(f"{'sub':>5}  {p.subtotal_gpu_hours:>8.1f}")
    print(f"{'+cont':>5}  {p.contingency_gpu_hours:>8.1f}")
    print(f"{'TOTAL':>5}  {p.total_gpu_hours:>8.1f}  {_fmt_inr(p.total_inr):>12}")
    budget_h = s.gpu.total_budget_gpu_hours
    print(f"Budget: {'TBD' if budget_h is None else f'{budget_h:.1f} h'}   spent: {spent:.2f} h")
    if p.fits is False:
        print("WARNING: plan exceeds budget - propose cuts before Phase 5.")
    missing = s.gpu.missing()
    if missing:
        print("Missing settings (configs/settings.yaml): " + ", ".join(missing))
    return 0


def cmd_cost(args: argparse.Namespace) -> int:
    s = load_research_settings()
    cfg = budget.load_costed_config(args.config)
    e = budget.estimate(cfg, s, budget.gpu_hours_logged())
    print(f"Config:            {args.config}  ({e.name})")
    print(
        f"Est. GPU-seconds:  {e.gpu_seconds:,.0f}  ({e.gpu_seconds / 3600:.2f} h)"
        f"  [rate: {cfg.workload.rate_source}]{'  (hit hard cap)' if e.capped else ''}"
    )
    print(f"Est. cost:         {_fmt_inr(e.inr)}")
    print(
        f"Hard cap:          {cfg.caps.max_gpu_seconds:,.0f} GPU-s"
        f"{'' if cfg.caps.max_steps is None else f', {cfg.caps.max_steps} steps'}"
    )
    if e.remaining_before_h is not None and e.remaining_after_h is not None:
        print(
            f"Budget remaining:  {e.remaining_before_h:.2f} h -> after job "
            f"{e.remaining_after_h:.2f} h"
        )
    if e.over_single_job_cap is None:
        print("Max single job:    TBD - cannot auto-approve")
    elif e.over_single_job_cap:
        print("Max single job:    OVER CAP - needs human approval")
    else:
        print("Max single job:    within cap")
    if e.missing_settings:
        print("Missing settings:  " + ", ".join(e.missing_settings))
    return 0


def cmd_future(args: argparse.Namespace) -> int:
    print(
        f"`make {args.target}` is built in Phase {FUTURE_TARGETS[args.target]}; not available yet."
    )
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="probeguard")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("budget", help="print per-phase GPU budget plan").set_defaults(func=cmd_budget)
    cost = sub.add_parser("cost", help="estimate GPU cost of an experiment config")
    cost.add_argument("--config", required=True)
    cost.set_defaults(func=cmd_cost)
    fut = sub.add_parser("future", help="placeholder for later-phase targets")
    fut.add_argument("target", choices=sorted(FUTURE_TARGETS))
    fut.set_defaults(func=cmd_future)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    sys.exit(main())
