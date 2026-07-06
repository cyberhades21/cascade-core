"""Terminal-friendly rendering of a simulation report."""

from __future__ import annotations


def format_cli_summary(report: dict) -> str:
    banner = report["risk_banner"]
    lines = [
        "",
        "=" * 70,
        f"  CASCADE SIMULATION REPORT — {report['simulation_id']}",
        "=" * 70,
        f"  Signal     : {banner['title']}",
        "",
        "  STIMULUS",
        f"  {report['stimulus'].get('text', '')[:120]}",
        "",
        "  FAULT LINES DETECTED",
    ]
    for fl in report["fault_lines"]:
        lines.append(f"  [{fl['severity']:8}] {fl['title']} (index {fl['severity_index']}/10)")
        lines.append(f"            {fl['description'][:100]}")
    if not report["fault_lines"]:
        lines.append("  None detected.")

    lines += [
        "",
        "  HIGH-VARIANCE AGENTS (top 5)",
    ]
    for a in report["high_variance_agents"][:5]:
        trend = "+" if a["trend"] == "up" else "-"
        lines.append(
            f"  {trend} {a['demographic'][:35]:35} "
            f"action={a['action']:12} delta={a['delta_percent']:>4}%"
        )

    sent = report["aggregate_sentiment"]
    lines += [
        "",
        "  AGGREGATE SENTIMENT",
        f"  Hostile {sent['hostile_percent']}% | Tense {sent['tense_percent']}% | "
        f"Passive {sent['passive_percent']}% | Volatile total {sent['volatile_percent']}%",
        "",
        "  RECOMMENDED ACTION",
        f"  {report['recommended_action']['title']}",
        f"  {report['recommended_action']['description'][:160]}",
        "=" * 70,
        "",
    ]
    return "\n".join(lines)
