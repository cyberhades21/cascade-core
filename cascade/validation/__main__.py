#!/usr/bin/env python3
"""Placebo battery CLI — engine-agnostic regression gate.

Usage:
  python -m cascade.validation placebo --run   [--vertical DIR] [--depth FAST] [--limit N]
  python -m cascade.validation placebo --score [--vertical DIR] [--latest] [--json]

Reads/writes sims via cascade.api.db.store; respects the same DB the API uses.
Requires the target vertical to ship a ``placebo_stimuli.json`` battery file
(``<vertical_dir>/placebo_stimuli.json`` by default) — see
``verticals/corporate_risk`` for the reference shape.
"""

from __future__ import annotations

import argparse
import json
import sys

from ..vertical.context import get_vertical


def cmd_placebo(args: argparse.Namespace) -> None:
    from . import placebo
    from ..api.db import store

    store.init_db()
    ctx = get_vertical(args.vertical)

    if args.run:
        print("\n  Placebo battery — costs LLM tokens (one full sim per stimulus)")
        sim_ids = placebo.run_battery(
            ctx, persist=store.save_simulation, depth=args.depth, limit=args.limit,
        )
        print(f"\n  ran {len(sim_ids)} placebo sims; score with: "
              f"python -m cascade.validation placebo --score")
        return

    summary = placebo.score_battery(
        list_recent=store.list_simulations, latest=args.latest,
    )
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    print("\n  Placebo battery score (inert stimuli — every CRITICAL is a false positive)")
    if not summary["n_sims"]:
        print("  no completed placebo sims found — run with: placebo --run")
        return
    print(f"  sims                 : {summary['n_sims']}")
    print(f"  severity dist        : {summary['severity_distribution']}")
    pct = summary["pct_critical"]
    print(f"  % CRITICAL           : {pct:.1%}" if pct is not None else "  % CRITICAL           : n/a")
    print(f"  mean fault lines     : {summary['mean_fault_lines']}")
    print(f"  mean anomalies       : {summary['mean_anomalies']}")
    print(f"  mean |net sentiment| : {summary['mean_abs_net_sentiment']}")
    for row in summary["per_sim"]:
        print(f"    {row['sim_id']}  severity={str(row['severity']):8} "
              f"fault_lines={row['fault_lines']:>2} anomalies={row['anomalies']:>2}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="cascade.validation",
        description="Cascade engine — validation harness (false-positive / severity-inflation regression gate)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("placebo", help="negative-control battery")
    sp.add_argument("--vertical", default=None, help="Vertical bundle directory (default: CASCADE_VERTICAL_DIR)")
    g = sp.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", action="store_true", help="run the battery (costs tokens)")
    g.add_argument("--score", action="store_true", help="score completed placebo sims (free)")
    sp.add_argument("--depth", default="", help="manifest depth_tiers key (default: all tiers)")
    sp.add_argument("--limit", type=int, default=None, help="run only the first N stimuli")
    sp.add_argument("--latest", action="store_true",
                     help="score only the most recent battery run (sims since the last 30-min gap)")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_placebo)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
