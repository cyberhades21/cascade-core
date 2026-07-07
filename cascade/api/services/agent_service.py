"""Agent dossier builder — generic facts + insights from the seed envelope.

Facts are the agent's scalar/short-list attributes rendered as labeled rows;
insights come from derived sensitivity tags (manifest rules), documented
relationships, and status flags. Verticals that want richer dossiers override
attribute naming in their seeds — no per-type code here.
"""

from __future__ import annotations

from typing import Any

from cascade.agents import blocks

# Attributes rendered elsewhere (or too bulky for a fact row).
_SKIP_ATTRS = {"relationships", "rhetorical_positions", "vote_bank_state"}

_PCT_HINTS = ("_pct", "_percent", "approval", "share")


def _fact_kind(key: str, value: Any) -> str:
    if isinstance(value, (int, float)) and any(h in key for h in _PCT_HINTS):
        return "pct"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "tags"
    return "text"


def build_dossier(a: Any, ctx=None) -> dict:
    attr = a.attributes or {}
    facts: list[dict] = []
    insights: list[dict] = []

    for key, value in attr.items():
        if key in _SKIP_ATTRS or key.startswith("_"):
            continue
        if isinstance(value, dict):
            continue
        if isinstance(value, list):
            if not value or not isinstance(value[0], (str, int, float)):
                continue
            value = [str(v) for v in value[:4]]
        elif isinstance(value, str):
            if not value.strip():
                continue
            value = value[:140]
        elif not isinstance(value, (int, float, bool)):
            continue
        label = key.replace("_", " ").title()
        facts.append({"label": label, "value": value, "kind": _fact_kind(key, value)})
        if len(facts) >= 10:
            break

    # Derived sensitivity tags (manifest attribute-threshold rules + rebel/status).
    if getattr(a, "vertical", None) is not None:
        for tag in blocks.derived_sensitivities(a):
            tone = "risk" if any(w in tag for w in ("knife", "under", "strapped", "rebel", "unpopular")) else (
                "good" if any(w in tag for w in ("strong", "loyalist", "government")) else "neutral"
            )
            insights.append({"text": tag.replace("-", " ").upper(), "tone": tone})

    # Status flag.
    status = (attr.get("status") or "").lower()
    if "ruling" in status or "incumbent" in status:
        insights.append({"text": "IN POWER", "tone": "good"})
    elif "opposition" in status:
        insights.append({"text": "IN OPPOSITION", "tone": "risk"})

    # Documented relationships as ally/rival insights.
    def _display(rid: str) -> str:
        if ctx is not None:
            return ctx.issuers.display(rid) or rid
        return rid.replace("_", " ").upper()

    rels = attr.get("relationships", {}) or {}
    allies = sorted([(k, v) for k, v in rels.items() if isinstance(v, (int, float)) and v >= 0.4], key=lambda x: -x[1])
    rivals = sorted([(k, v) for k, v in rels.items() if isinstance(v, (int, float)) and v <= -0.4], key=lambda x: x[1])
    for k, v in allies[:3]:
        insights.append({"text": f"ALLY: {_display(k)} ({v:+.2f})", "tone": "good"})
    for k, v in rivals[:3]:
        insights.append({"text": f"RIVAL: {_display(k)} ({v:+.2f})", "tone": "risk"})

    return {"facts": facts, "insights": insights[:10]}
