"""Opponent Move Tree — lightweight projection of a rival's most likely
counter-moves and their effect on the original actor's position.

Design: one LLM call per opponent (not a full cascade) grounded in seed-data
levers, the original fault lines, and the opponent's behavioral profile. Fast,
cheap, and can be promoted to a full cascade on demand.
"""

from __future__ import annotations

import json
import re

from ..reporting.report import _domain_role


def _extract_opponent_levers(agent_map: dict, agent_id: str, ctx=None) -> dict:
    """Pull seed attributes for a single agent into a structured levers dict."""

    def _display(aid: str) -> str:
        if ctx is not None:
            return ctx.issuers.display(aid) or aid
        return aid.replace("_", " ").upper()

    ag = agent_map.get(agent_id)
    if not ag:
        return {}
    attrs = getattr(ag, "attributes", {}) or {}
    rels = attrs.get("relationships", {}) or {}

    allies = sorted(
        [(rid, v) for rid, v in rels.items() if isinstance(v, (int, float)) and v >= 0.4],
        key=lambda x: x[1], reverse=True,
    )[:3]
    rivals = sorted(
        [(rid, v) for rid, v in rels.items() if isinstance(v, (int, float)) and v <= -0.4],
        key=lambda x: x[1],
    )[:3]

    return {
        "name": getattr(ag, "name", agent_id),
        "agent_id": agent_id,
        "levers": (attrs.get("levers", []) or attrs.get("flagship_schemes", []))[:3],
        "key_people": (attrs.get("key_people", []) or attrs.get("key_ministers", []))[:3],
        "alliance": attrs.get("alliance", ""),
        "weaknesses": attrs.get("weaknesses", [])[:3],
        "behavioral_traits": (getattr(ag, "behavioral_traits", []) or attrs.get("behavioral_traits", []))[:4],
        "historical_profile": (getattr(ag, "historical_profile", "") or attrs.get("context", ""))[:300],
        "rhetorical_positions": attrs.get("rhetorical_positions", {}),
        "sensitivity_tags": getattr(ag, "sensitivity_tags", [])[:5],
        "allies": [_display(rid) for rid, _ in allies],
        "rivals": [_display(rid) for rid, _ in rivals],
    }


def _levers_text(levers: dict) -> str:
    """Format a levers dict into a compact text block for the LLM prompt."""
    lines = [f"  [{levers['name']}]"]
    if levers.get("levers"):
        lines.append(f"    Levers: {', '.join(levers['levers'])}")
    if levers.get("key_people"):
        lines.append(f"    Key people: {', '.join(levers['key_people'])}")
    if levers.get("alliance"):
        lines.append(f"    Alliance: {levers['alliance']}")
    if levers.get("weaknesses"):
        lines.append(f"    Weaknesses: {', '.join(levers['weaknesses'])}")
    if levers.get("allies"):
        lines.append(f"    Allies: {', '.join(levers['allies'])}")
    if levers.get("rivals"):
        lines.append(f"    Rivals: {', '.join(levers['rivals'])}")
    if levers.get("behavioral_traits"):
        lines.append(f"    Behavioral traits: {', '.join(levers['behavioral_traits'])}")
    return "\n".join(lines)


def _project_opponent_moves(
    opponent_levers: dict,
    stimulus: dict,
    fault_lines: list[dict],
    actor_name: str,
    moves_per_opponent: int = 2,
    ctx=None,
) -> list[dict]:
    """One LLM call: project the top N counter-moves for a single opponent."""
    from ..llm.provider import get_llm_response

    fault_block = "\n".join(
        f"  - FL-{i+1}: {fl['title']} ({fl['severity']} severity) — {fl.get('description','')[:80]}"
        for i, fl in enumerate(fault_lines[:5])
    ) or "  None significant."

    levers_text = _levers_text(opponent_levers)
    opp_name = opponent_levers["name"]

    prompt = f"""{_domain_role(ctx)} The actor {actor_name} just issued the following stimulus, which has triggered the fault lines below.

STIMULUS (by {actor_name}): "{stimulus.get('text', '')}"

FAULT LINES CURRENTLY ACTIVE (from the cascade — these are the open wounds):
{fault_block}

Now model {opp_name}'s most likely counter-moves. Use ONLY their real levers below.

{opp_name} LEVERS:
{levers_text}

Project {moves_per_opponent} counter-moves {opp_name} is most likely to make. For each:
- Name the specific lever they pull (a named lever, channel, alliance partner, or venue — from their levers above)
- Identify which active fault line this move targets or widens
- Name which agents/blocs in {actor_name}'s coalition are most likely to flip or waver
- Estimate the window before this move becomes effective
- Describe one defensive option the model shows is available to {actor_name} before this lands — a modeled possibility, not an instruction

Respond ONLY with a JSON array of {moves_per_opponent} objects, each with:
  "move": one sentence — the concrete counter {opp_name} makes, naming a real lever (a projection of {opp_name}'s modeled behavior)
  "likelihood": "HIGH" | "MEDIUM" | "LOW"
  "targets_fault_line": the title of the active fault line this exploits (or "NEW CLEAVAGE" if new)
  "likely_flips": array of 1-3 agent names or blocs that waver
  "preempt_window": one phrase — timing + mechanism (e.g. "48-72H — requires organising a public response", "IMMEDIATE — broadcast statement")
  "your_counter": one sentence — the defensive option the model shows is available to {actor_name}, naming a real lever; phrase as "if {{actor_name}} activates {{lever}}, the model projects {{outcome}}" — a modeled possibility, not an instruction to act

Do NOT instruct {actor_name} to direct, task, or command any real organization or person. Both "move" and
"your_counter" are modeled projections — what the simulation shows a modeled actor may do — not directives.
No text outside the JSON array."""

    system_msg = (
        _domain_role(ctx)
        + " You project opponent counter-moves and the modeled defensive options available in "
        "response — you do not instruct, direct, or command any real person or organization. "
        "Respond only with valid JSON."
    )

    try:
        raw = get_llm_response(prompt, system=system_msg)
        raw = raw.strip()
        m = re.search(r'\[[\s\S]*\]', raw)
        if m:
            raw = m.group(0)
        result = json.loads(raw)
        if not isinstance(result, list) or not result:
            raise ValueError("empty or non-list result")
        moves = []
        for item in result[:moves_per_opponent]:
            moves.append({
                "move": str(item.get("move", "")),
                "likelihood": str(item.get("likelihood", "MEDIUM")).upper(),
                "targets_fault_line": str(item.get("targets_fault_line", "")),
                "likely_flips": item.get("likely_flips", []) if isinstance(item.get("likely_flips"), list) else [],
                "preempt_window": str(item.get("preempt_window", "")),
                "your_counter": str(item.get("your_counter", "")),
                "projected": True,
                "cascade_sim_id": None,
            })
        return moves
    except Exception:
        # Structured fallback using seed data. Index-safe: many agents have
        # empty levers AND behavioral_traits, so guard every [0] access — this
        # is the error-handling path and must never raise.
        top_fl = fault_lines[0] if fault_lines else None
        fallback_moves = []
        if top_fl:
            levers = opponent_levers.get("levers") or []
            traits = opponent_levers.get("behavioral_traits") or []
            lever_or_trait = (
                levers[0] if levers
                else traits[0] if traits
                else "their established positioning"
            )
            fallback_moves.append({
                "move": f"{opp_name} frames the '{top_fl['title']}' cleavage as evidence of {actor_name}'s failure, invoking {lever_or_trait}.",
                "likelihood": "HIGH",
                "targets_fault_line": top_fl["title"],
                "likely_flips": [],
                "preempt_window": "48-72H — requires coordinated messaging",
                "your_counter": f"If a concrete concession on '{top_fl['title']}' is made before {opp_name} claims the narrative, the model projects this exposure is reduced.",
                "projected": True,
                "cascade_sim_id": None,
            })
        return fallback_moves


def build_opponent_tree(
    report: dict,
    agent_map: dict | None,
    max_opponents: int = 3,
    moves_per_opponent: int = 2,
    ctx=None,
) -> list[dict]:
    """Build the opponent move tree from an existing completed report.

    Opposing actors are drawn from the vertical's *named* agent types (the
    manifest's search-enabled types — major actors with real levers), excluding
    the issuing entity. Returns [] if agent_map is None.
    """
    if not agent_map:
        return []

    reactions = report.get("raw_reactions", [])
    fault_lines = report.get("fault_lines", [])
    stimulus = report.get("stimulus") or report.get("stimulus_obj") or {}
    actor_name = stimulus.get("issuing_entity", "the issuing entity")
    issuing_entity_id = stimulus.get("_issuing_entity_id") or stimulus.get("issuing_entity", "")

    named_types: set[str] | None = None
    if ctx is not None:
        named_types = {
            t for t, cfg in ctx.manifest.agent_types.items() if cfg.search_enabled
        } or None

    # "amplify" = spreading the anti-issuer narrative; the others are direct
    # opposition. Sentiment is keyed "post_sentiment" in the reaction dict.
    OPPOSING_ACTIONS = {"oppose", "defect", "mobilise", "conditional", "amplify"}
    oppose_reactions = [
        r for r in reactions
        if r.get("action") in OPPOSING_ACTIONS
        and (named_types is None or r.get("agent_type") in named_types)
        and r.get("agent_id") != issuing_entity_id
        and r.get("post_sentiment", r.get("pre_sentiment", 0)) < 0.3
    ]
    oppose_reactions.sort(key=lambda r: float(r.get("intensity", 0)), reverse=True)

    seen: set[str] = set()
    top_opponents: list[dict] = []
    for r in oppose_reactions:
        aid = r.get("agent_id", "")
        if aid and aid not in seen and len(top_opponents) < max_opponents:
            seen.add(aid)
            top_opponents.append(r)

    if not top_opponents:
        return []

    tree: list[dict] = []
    for opp_reaction in top_opponents:
        opp_id = opp_reaction["agent_id"]
        levers = _extract_opponent_levers(agent_map, opp_id, ctx)
        if not levers:
            continue
        moves = _project_opponent_moves(levers, stimulus, fault_lines, actor_name, moves_per_opponent, ctx)
        tree.append({
            "opponent_id": opp_id,
            "opponent_name": levers["name"],
            "intensity": float(opp_reaction.get("intensity", 0)),
            "moves": moves,
        })

    return tree
