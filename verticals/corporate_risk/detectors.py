"""Corporate-risk anomaly detectors (fork extension example).

Wired via ``vertical.json`` → ``extra_detectors_module``. The engine calls
``detect(reactions, report_parts, ctx)`` after its built-in detectors and folds
the returned ``{"kind", "text", ...}`` dicts into the same capped anomaly list.
Failures here never break a report (the caller swallows exceptions), but keep
these detectors deterministic and cheap anyway.
"""

from __future__ import annotations

# A department heatmap segment at or below this sentiment is treated as cracked
# for retention purposes (matches the report's CRITICAL stability band).
_RETENTION_SENTIMENT_FLOOR = -0.4

# Employee-segment actions that count as organizing signals.
_ORGANIZING_ACTIONS = {"mobilise", "defect"}


def _retention_risk(reactions: list[dict], segment_heatmap: list[dict]) -> list[dict]:
    """Departments whose rolled-up sentiment cracked: retention exposure, since
    the members driving the number are the ones with outside options."""
    out = []
    for seg in segment_heatmap or []:
        if float(seg.get("sentiment", 0)) <= _RETENTION_SENTIMENT_FLOOR:
            out.append({
                "kind": "retention_risk",
                "text": (
                    f"RETENTION RISK — {seg['name']} rolled up at {seg['sentiment']:+.2f}; "
                    "expect resignations to lead any public reaction from this department."
                ),
                "segment_id": seg.get("segment_id", seg.get("name", "")),
                "metrics": {"sentiment": seg.get("sentiment", 0)},
            })
    return out[:2]


def _organizing_momentum(reactions: list[dict]) -> list[dict]:
    """Two or more workforce segments choosing mobilise/defect in one cascade is
    organizing momentum, not isolated grievance."""
    movers = [
        r for r in reactions
        if r.get("agent_type") == "employee_segment"
        and r.get("action") in _ORGANIZING_ACTIONS
    ]
    if len(movers) < 2:
        return []
    names = ", ".join(r.get("agent_name", "?") for r in movers[:4])
    return [{
        "kind": "organizing_momentum",
        "text": (
            f"ORGANIZING MOMENTUM — {len(movers)} workforce segments moved to "
            f"mobilise/defect in the same cascade ({names}); treat as a coordinated "
            "labor-relations event, not separate complaints."
        ),
        "metrics": {"count": len(movers)},
    }]


def detect(reactions: list[dict], report_parts: dict, ctx=None) -> list[dict]:
    segment_heatmap = report_parts.get("segment_heatmap") or []
    return _retention_risk(reactions, segment_heatmap) + _organizing_momentum(reactions)
