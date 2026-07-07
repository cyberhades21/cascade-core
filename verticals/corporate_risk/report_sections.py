"""Corporate-risk report sections (fork extension example).

Wired via ``vertical.json`` → ``vertical_report_sections``. ``build_report``
calls ``build_sections(report, ctx)`` after assembling the generic report and
attaches the result under ``report["vertical_sections"]``. The PDF templates
render each section generically as ``{title, summary, rows: [{label, value}]}``.
"""

from __future__ import annotations


def _morale_word(sentiment: float) -> str:
    if sentiment <= -0.4:
        return "cracked"
    if sentiment <= -0.1:
        return "strained"
    if sentiment < 0.3:
        return "steady"
    return "energised"


def build_sections(report: dict, ctx=None) -> dict:
    heatmap = report.get("segment_heatmap") or []
    if not heatmap:
        return {}

    ranked = sorted(heatmap, key=lambda d: d.get("sentiment", 0))
    rows = [
        {
            "label": d.get("name", d.get("segment_id", "?")),
            "value": (
                f"{d.get('sentiment', 0):+.2f} — {_morale_word(float(d.get('sentiment', 0)))}"
                + (f" ({d['n_agents']} segments rolled up)" if d.get("n_agents") else "")
            ),
        }
        for d in ranked
    ]
    cracked = [d["name"] for d in ranked if float(d.get("sentiment", 0)) <= -0.4]
    summary = (
        f"Deterministic roll-up of department sentiment for this cascade. "
        + (f"Cracked: {', '.join(cracked)}." if cracked else "No department cracked.")
    )
    return {
        "department_morale": {
            "title": "Department Morale Index",
            "summary": summary,
            "rows": rows,
        }
    }
