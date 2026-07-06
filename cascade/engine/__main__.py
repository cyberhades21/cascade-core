"""CLI smoke runner: python -m cascade.engine --vertical <dir> --stimulus "<text>"

Runs a full simulation from the terminal. With CASCADE_LLM_PROVIDER=mock this
needs no network or API keys — useful for verifying a vertical bundle end to
end before wiring it into the API.
"""

from __future__ import annotations

import argparse
import json
import sys

from ..vertical.context import get_vertical
from .engine import run_simulation


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m cascade.engine",
        description="Run a cascade simulation from the command line.",
    )
    parser.add_argument("--vertical", help="Vertical bundle directory (default: CASCADE_VERTICAL_DIR)")
    parser.add_argument("--stimulus", required=True, help="Stimulus text the actors react to")
    parser.add_argument("--issuer", default="", help="Issuing entity (label, alias, or agent id)")
    parser.add_argument("--type", default="policy", dest="stim_type", help="Stimulus type (default: policy)")
    parser.add_argument("--depth", default="", help="Simulation depth (manifest depth_tiers key; default: all tiers)")
    parser.add_argument("--scope", default="SYSTEM_WIDE", help="Stimulus scope label")
    parser.add_argument("--json", action="store_true", help="Print the full report JSON instead of the summary")
    args = parser.parse_args()

    ctx = get_vertical(args.vertical)
    stimulus = {
        "type": args.stim_type,
        "issuing_entity": args.issuer,
        "scope": args.scope,
        "text": args.stimulus,
    }
    if args.depth:
        stimulus["depth"] = args.depth

    report = run_simulation(stimulus, ctx=ctx)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
        return 0

    try:
        from ..reporting.cli_summary import format_cli_summary
        print(format_cli_summary(report))
    except ImportError:
        reactions = report.get("reactions", [])
        usage = report.get("llm_usage", {}).get("summary", {})
        print(f"\nSimulation {report.get('simulation_id')} — vertical '{ctx.manifest.name}'")
        print(f"  Reactions: {len(reactions)}")
        print(f"  Fault lines: {report.get('fault_lines', [])}")
        print(f"  LLM calls: {usage.get('calls', 0)} | tokens: {usage.get('total_tokens', 0)} "
              f"| cost: ${usage.get('cost_usd', 0.0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
