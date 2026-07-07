"""Assembles the raw simulation reactions into the final structured report.

Matches the /api/simulations/{id}/results JSON contract (docs/REPORT_CONTRACT.md).
Domain language comes from the VerticalContext: analyst framing, incumbent
facts, segment naming, and rule-based action tables are all manifest-driven.
"""

from __future__ import annotations

import datetime as dt
import importlib
import json
import os
import re

from ..llm.json_parser import parse_llm_json
from .anomalies import extract_anomalies_structured


def _report_llm_kwargs() -> dict:
    """Provider/model override for narrative + recommendation synthesis calls.

    Lets report generation run on a stronger model than the per-agent cascade
    without touching the hundreds of agent calls per round. Blank = inherit
    CASCADE_LLM_PROVIDER / the provider's default model.
    """
    kwargs: dict = {}
    provider = os.getenv("CASCADE_REPORT_LLM_PROVIDER", "").strip()
    model = os.getenv("CASCADE_REPORT_LLM_MODEL", "").strip()
    if provider:
        kwargs["provider"] = provider
    if model:
        kwargs["model"] = model
    return kwargs


def _domain_role(ctx, perspective: str = "") -> str:
    """The analyst persona line used by report-synthesis prompts."""
    domain = ""
    if ctx is not None:
        domain = ctx.manifest.description or ctx.manifest.name
    base = (
        f"You are a modeling analyst for this domain: {domain}."
        if domain else "You are a senior simulation modeling analyst."
    )
    if perspective:
        base += (
            f" You are producing a decision-support brief for the {perspective}; frame the "
            "analysis from their vantage point. Everything you write is a projection of what "
            "modeled actors may do — you do not instruct, direct, or command any real person "
            "or organization."
        )
    else:
        base += (
            " You project what modeled actors may do and what the simulation shows — you do "
            "not instruct, direct, or command any real person or organization."
        )
    return base


_ABBR_TAIL = re.compile(r"(?:[A-Z]\.){1,3}$")


def _split_into_bullets(text: str) -> list[str]:
    """Split prose into sentence-ish bullets on '.'/';' + whitespace, without
    breaking after a run of single-capital initials — those are abbreviations,
    not sentence ends."""
    if not text:
        return []
    raw = re.split(r"(?<=[.;])\s+", text.strip())
    merged: list[str] = []
    for part in raw:
        if merged and _ABBR_TAIL.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return [b.strip() for b in merged if b.strip()]


_SEVERITY_THRESHOLDS = [
    (0.75, "CRITICAL", "#FF3B30"),
    (0.50, "HIGH",     "#E85D24"),
    (0.30, "ELEVATED", "#FFCC00"),
    (0.0,  "LOW",      "#3B8BD4"),
]


def _severity(intensity: float) -> tuple[str, str]:
    for threshold, label, color in _SEVERITY_THRESHOLDS:
        if intensity >= threshold:
            return label, color
    return "LOW", "#3B8BD4"


def _segment_stability(sentiment: float) -> tuple[str, str]:
    if sentiment <= -0.4:
        return "CRITICAL", "#FF3B30"
    elif sentiment <= -0.15:
        return "HIGH", "#E85D24"
    elif sentiment <= 0.05:
        return "ELEVATED", "#FFCC00"
    else:
        return "STABLE", "#3B8BD4"


def _compound_signal(
    fault_lines: list[dict],
    aggregate_sentiment: dict,
    segment_stats: dict,
) -> dict:
    """Factual compound signal readout — measured quantities, not a verdict."""
    n_fl = len(fault_lines)
    total_agents = aggregate_sentiment.get("total_agents", 1) or 1
    hostile = aggregate_sentiment.get("hostile", 0)
    tense = aggregate_sentiment.get("tense", 0)
    volatile_frac = (hostile + tense) / total_agents
    segments_below = (segment_stats or {}).get("critical_count", 0)

    if n_fl == 0:
        title = "No fault lines detected"
    else:
        parts = [f"{n_fl} fault line{'s' if n_fl != 1 else ''} active"]
        parts.append(f"{volatile_frac:.0%} hostile+tense agents")
        if segments_below:
            parts.append(f"{segments_below} segment{'s' if segments_below != 1 else ''} below threshold")
        title = " | ".join(parts)

    return {
        "title": title,
        "fault_lines_count": n_fl,
        "hostile_tense_pct": round(volatile_frac, 4),
        "segments_below_threshold": segments_below,
    }


_AS_A_RE = re.compile(
    r'^As\s+(?:(?:a|an|the)\s+)?[^,\.]{3,120}[,\.]\s*',
    re.IGNORECASE,
)


def _clip_clean(text: str, limit: int = 220) -> str:
    """Trim text to at most `limit` chars, cutting on a sentence boundary."""
    text = text.strip()
    if len(text) <= limit:
        return text
    window = text[:limit]
    for sep in (".", "?", "!", ";"):
        idx = window.rfind(sep)
        if idx > limit // 2:
            return window[:idx + 1] + " …"
    last_space = window.rfind(" ")
    if last_space > limit // 2:
        return window[:last_space] + " …"
    return window + "…"


def _strip_agent_voice(reason: str, agent_name: str) -> str:
    """Convert first-person agent reasoning into third-person analyst prose for
    customer-facing fault line descriptions."""
    text = reason.strip()
    if agent_name and text.startswith(f"As {agent_name}"):
        tail = text[len(f"As {agent_name}"):].lstrip(" ,")
        if tail:
            return tail[0].upper() + tail[1:]
    m = _AS_A_RE.match(text)
    if m:
        remainder = text[m.end():]
        remainder = remainder[0].upper() + remainder[1:] if remainder else remainder
        return f"{agent_name}: {remainder}"
    if text.startswith("I ") or text.startswith("I'") or text.startswith("I,"):
        return f"{agent_name}: {text}"
    if re.match(r'^Given (?:my|our)\b', text, re.IGNORECASE):
        return f"{agent_name}: {text}"
    return text


def _collect_sensitivity_anchors(agent_map: dict | None) -> list[str]:
    """Gather known sensitivity-tag axes from seed data to anchor novelty scoring."""
    anchors: set[str] = set()
    if not agent_map:
        return []
    for ag in agent_map.values():
        tags = getattr(ag, "sensitivity_tags", None) or []
        for t in tags:
            if isinstance(t, str) and t.strip():
                anchors.add(t.replace("_", " "))
    return sorted(anchors)


def _sentiment_phrase(pre: float, post: float) -> str:
    """Translate a pre→post sentiment shift into plain consequence language."""
    delta = post - pre
    if abs(delta) < 0.05:
        return "barely moved"
    direction = "toward" if delta > 0 else "against"
    magnitude = abs(delta)
    if magnitude >= 0.4:
        adverb = "swung sharply"
    elif magnitude >= 0.2:
        adverb = "moved significantly"
    else:
        adverb = "shifted"
    return f"{adverb} {direction} the stimulus"


def _extract_actor_levers(
    agent_map: dict | None,
    perspective: str,
    reactions: list[dict],
    ctx=None,
    max_actors: int = 4,
) -> str:
    """Build a LEVERS AVAILABLE block from seed data for the acting actor + top
    opponents. Lever attributes are generic seed conventions: ``levers`` (or
    ``flagship_schemes``), ``key_people`` (or ``key_ministers``), ``alliance``,
    ``weaknesses``, ``relationships``."""
    if not agent_map:
        return ""

    def _display(agent_id: str) -> str:
        if ctx is not None:
            return ctx.issuers.display(agent_id) or agent_id
        return agent_id.replace("_", " ").upper()

    def _actor_block(agent_id: str, label: str) -> str | None:
        ag = agent_map.get(agent_id)
        if not ag:
            return None
        attrs = getattr(ag, "attributes", {}) or {}
        lines = [f"  [{label}: {getattr(ag, 'name', agent_id)}]"]

        levers = attrs.get("levers", []) or attrs.get("flagship_schemes", [])
        if levers:
            lines.append(f"    Levers: {', '.join(str(s) for s in levers[:3])}")

        people = attrs.get("key_people", []) or attrs.get("key_ministers", [])
        if people:
            lines.append(f"    Key people: {', '.join(str(m) for m in people[:3])}")

        alliance = attrs.get("alliance", "")
        if alliance:
            lines.append(f"    Alliance: {alliance}")

        weaknesses = attrs.get("weaknesses", [])
        if weaknesses:
            lines.append(f"    Weaknesses: {', '.join(str(w) for w in weaknesses[:3])}")

        rels = attrs.get("relationships", {}) or {}
        allies = sorted(
            [(rid, v) for rid, v in rels.items() if isinstance(v, (int, float)) and v >= 0.4],
            key=lambda x: x[1], reverse=True,
        )[:2]
        rivals = sorted(
            [(rid, v) for rid, v in rels.items() if isinstance(v, (int, float)) and v <= -0.4],
            key=lambda x: x[1],
        )[:2]
        if allies:
            lines.append(f"    Allies: {', '.join(_display(rid) for rid, _ in allies)}")
        if rivals:
            lines.append(f"    Rivals: {', '.join(_display(rid) for rid, _ in rivals)}")

        return "\n".join(lines) if len(lines) > 1 else None

    blocks: list[str] = []

    # Strip common suffixes the perspective string carries ("X strategist" → "X")
    perspective_bare = re.sub(r'\s+(strategist|advisor|analyst|team|side)$', '', perspective, flags=re.IGNORECASE).strip()
    actor_id = ctx.issuers.resolve(perspective_bare) if (ctx is not None and perspective_bare) else ""
    actor_block = _actor_block(actor_id, "ACTING ACTOR") if actor_id else None
    if actor_block:
        blocks.append(actor_block)

    oppose_reactions = [
        r for r in reactions
        if r.get("action") in ("oppose", "defect", "mobilise")
    ]
    oppose_reactions.sort(key=lambda r: float(r.get("intensity", 0)), reverse=True)
    seen_ids: set[str] = {actor_id}
    for r in oppose_reactions:
        if len(blocks) >= max_actors:
            break
        opp_id = r.get("agent_id", "")
        if opp_id in seen_ids:
            continue
        seen_ids.add(opp_id)
        ob = _actor_block(opp_id, "OPPONENT")
        if ob:
            blocks.append(ob)

    if not blocks:
        return ""

    return (
        "\nLEVERS AVAILABLE (draw on these for concrete action items — name real "
        "levers/people/alliances/weaknesses, do not invent them):\n"
        + "\n".join(blocks)
        + "\n"
    )


def _incumbent_fact(agent_map: dict | None) -> str:
    """One-line hard fact stating who actually holds power in this seed, so LLM
    calls don't default to real-world priors. Returns "" when no agent carries
    status == ruling/incumbent."""
    if not agent_map:
        return ""
    for ag in agent_map.values():
        attrs = getattr(ag, "attributes", {}) or {}
        if attrs.get("status") not in ("ruling", "incumbent"):
            continue
        name = getattr(ag, "name", "")
        leader = attrs.get("leader", "")
        lead_clause = f"; its leader is {leader}" if leader else ""
        return (
            f"GOVERNING FACT (do not contradict): {name} currently sets direction in this "
            f"system{lead_clause}. Every other actor is outside power unless explicitly "
            f"listed under LEVERS AVAILABLE — do not invent a title, office, or mandate "
            f"for anyone else.\n"
        )
    return ""


def _merge_fault_candidates(candidates: list[dict], agent_map: dict | None) -> list[dict]:
    """Collapse semantically-equivalent fault-line candidates into final fault lines.

    Gated by env ``CASCADE_CLUSTER_EMBED`` (default off). When enabled and
    embeddings are reachable, near-duplicate titles are merged (highest-intensity
    representative kept, ``triggered_by_agent`` unioned) and a ``novelty`` score is
    attached (high => NOVEL CLEAVAGE). When disabled or embeddings unavailable,
    falls back to exact-string behaviour: one fault line per candidate.
    """
    def _finalize(reps: list[dict], novelty: list[float] | None) -> list[dict]:
        out: list[dict] = []
        for i, c in enumerate(reps):
            sev_label, _ = _severity(c["intensity"])
            nov = novelty[i] if novelty and i < len(novelty) else None
            fault = {
                "id": f"FL-{len(out)+1:02d}",
                "title": c["title"],
                "description": c["description"],
                "severity": sev_label,
                "severity_index": round(c["intensity"] * 10, 1),
                "severity_index_max": 10,
                "triggered_by_agent": c["triggered_by_agent"],
                "segment_id": c.get("segment_id"),
                # Evidence receipts — grounding for the claim: the agent that
                # triggered it, the web sources behind their reaction, the
                # actor's own documented quotes, and the belief-alignment
                # verdict. All additive; sparse by design.
                "evidence": {
                    "agent_id": c.get("triggered_by_agent_id"),
                    "agent_name": c["triggered_by_agent"],
                    "sources": c.get("sources") or [],
                    "voice_quotes": c.get("voice_quotes") or [],
                    "voice_topic": c.get("voice_topic"),
                    "belief_alignment": c.get("belief_alignment") or {},
                },
            }
            if nov is not None:
                fault["novelty"] = nov
                if nov >= 0.55:
                    fault["novel_cleavage"] = True
            out.append(fault)
        return out

    if not candidates:
        return []

    flag = os.getenv("CASCADE_CLUSTER_EMBED", "").strip().lower() in ("1", "true", "yes", "on")
    if not flag:
        return _finalize(candidates, None)

    try:
        from ..ml.cluster import merge_fault_lines, novelty_scores

        titles = [c["title"] for c in candidates]
        mapping = merge_fault_lines(titles)

        # Group candidates by canonical index; keep highest-intensity representative.
        groups: dict[int, list[int]] = {}
        for i, canon in mapping.items():
            groups.setdefault(canon, []).append(i)

        reps: list[dict] = []
        for canon, members in groups.items():
            members_sorted = sorted(members, key=lambda i: candidates[i]["intensity"], reverse=True)
            rep = dict(candidates[members_sorted[0]])
            triggers = []
            for i in members_sorted:
                t = candidates[i].get("triggered_by_agent")
                if t and t not in triggers:
                    triggers.append(t)
            if len(triggers) > 1:
                rep["triggered_by_agent"] = triggers[0] + f" (+{len(triggers) - 1} more)"
            reps.append(rep)

        anchors = _collect_sensitivity_anchors(agent_map)
        novelty = novelty_scores([r["title"] for r in reps], anchors) if anchors else None
        return _finalize(reps, novelty)
    except Exception:
        return _finalize(candidates, None)


def _build_closing_case(
    fault_lines: list[dict], all_reactions: list[dict], propagation_log: list[dict],
) -> dict | None:
    """Pick the single highest-evidence fault line and assemble a deterministic
    narrative: trigger agent → its reasoning → how it propagated → the resulting
    fault line. No LLM call."""
    candidates = [fl for fl in (fault_lines or []) if (fl.get("evidence") or {}).get("agent_id")]
    if not candidates:
        return None

    def _evidence_richness(fl: dict) -> int:
        ev = fl.get("evidence") or {}
        return len(ev.get("sources") or []) + len(ev.get("voice_quotes") or [])

    chosen = max(candidates, key=_evidence_richness)
    ev = chosen.get("evidence") or {}
    trigger_agent_id = ev.get("agent_id")

    trigger_reaction = next(
        (r for r in (all_reactions or []) if r.get("agent_id") == trigger_agent_id), None,
    )

    propagated_to = [
        {
            "to_agent_id": p.get("to"),
            "delta_transferred": p.get("delta_transferred"),
            "target_sentiment_after": p.get("target_sentiment_after"),
        }
        for p in (propagation_log or [])
        if p.get("from") == trigger_agent_id
    ][:3]
    name_by_id = {r.get("agent_id"): r.get("agent_name") for r in (all_reactions or [])}
    for hop in propagated_to:
        hop["to_agent_name"] = name_by_id.get(hop["to_agent_id"], hop["to_agent_id"])

    return {
        "fault_line_title": chosen.get("title"),
        "severity": chosen.get("severity"),
        "severity_index": chosen.get("severity_index"),
        "trigger_agent_name": ev.get("agent_name"),
        "trigger_reasoning": (
            _strip_agent_voice(trigger_reaction.get("reason", ""), ev.get("agent_name", ""))
            if trigger_reaction else None
        ),
        "trigger_public_statement": trigger_reaction.get("public_statement") if trigger_reaction else None,
        "propagated_to": propagated_to,
        "sources": ev.get("sources") or [],
        "voice_quotes": ev.get("voice_quotes") or [],
    }


def build_report(
    simulation_id: str,
    stimulus: dict,
    all_reactions: list[dict],
    propagation_log: list[dict],
    agent_map: dict | None = None,
    ctx=None,
) -> dict:
    # Filter out parse-failed reactions before any reporting — internal noise,
    # not customer-facing data.
    parse_failure_count = sum(1 for r in all_reactions if r.get("_parse_failed"))
    all_reactions = [r for r in all_reactions if not r.get("_parse_failed")]

    heatmap_type = ctx.manifest.heatmap_type if ctx is not None else ""

    fault_candidates: dict[str, dict] = {}
    sub_threshold_candidates: dict[str, dict] = {}
    high_variance: list[dict] = []
    sentiment_by_segment: dict[str, dict] = {}

    for r in all_reactions:
        fl = r.get("fault_line")
        intensity = float(r.get("intensity", 0.0))
        pre = float(r.get("pre_sentiment", 0.0))
        post = float(r.get("post_sentiment", 0.0))
        delta = post - pre

        # 0.3 matches the ELEVATED threshold — anything ELEVATED/HIGH/CRITICAL
        # survives into the report; sub-ELEVATED noise is tallied separately.
        if fl and intensity >= 0.3:
            agent_id = r.get("agent_id", "")
            agent_name = r.get("agent_name", agent_id)
            segment_id = agent_id if (heatmap_type and r.get("agent_type") == heatmap_type) else None
            existing = fault_candidates.get(fl)
            if existing is None or intensity > existing["intensity"]:
                fault_candidates[fl] = {
                    "raw": fl,
                    "title": fl.upper().replace("_", " "),
                    "description": _strip_agent_voice(r.get("reason", ""), agent_name),
                    "intensity": intensity,
                    "triggered_by_agent": agent_name,
                    "triggered_by_agent_id": agent_id,
                    "segment_id": segment_id,
                    "sources": r.get("sources") or [],
                    "voice_quotes": r.get("voice_quotes") or [],
                    "voice_topic": r.get("voice_topic"),
                    "belief_alignment": r.get("belief_alignment") or {},
                }
        elif fl:
            # Below the ELEVATED cut — surfaced as a transparency section
            # rather than silently discarded.
            agent_name = r.get("agent_name", r.get("agent_id", ""))
            existing = sub_threshold_candidates.get(fl)
            if existing is None:
                sub_threshold_candidates[fl] = {
                    "raw": fl,
                    "title": fl.upper().replace("_", " "),
                    "max_intensity": intensity,
                    "agent_count": 1,
                    "example_agent": agent_name,
                }
            else:
                existing["agent_count"] += 1
                if intensity > existing["max_intensity"]:
                    existing["max_intensity"] = intensity
                    existing["example_agent"] = agent_name

        if abs(delta) >= 0.15:
            delta_pct = int(abs(delta / max(abs(pre), 0.01)) * 100) if pre != 0 else 100
            high_variance.append({
                "agent_id": r["agent_id"],
                "demographic": r["agent_name"],
                "pre_simulation_score": round(abs(pre), 2),
                "post_simulation_score": round(abs(post), 2),
                "delta_percent": delta_pct,
                "trend": "up" if delta > 0 else "down",
                "action": r.get("action", "silent"),
            })

        if heatmap_type and r.get("agent_type") == heatmap_type:
            sentiment_by_segment[r["agent_id"]] = {
                "name": r["agent_name"],
                "sentiment": round(post, 3),
            }

    # Merge semantically-equivalent fault-line candidates.
    fault_lines = _merge_fault_candidates(list(fault_candidates.values()), agent_map)
    fault_lines.sort(key=lambda x: x["severity_index"], reverse=True)

    sub_threshold_signals = sorted(
        (
            {
                "title": c["title"],
                "intensity": round(c["max_intensity"], 2),
                "agent_count": c["agent_count"],
                "example_agent": c["example_agent"],
            }
            for c in sub_threshold_candidates.values()
        ),
        key=lambda x: (x["agent_count"], x["intensity"]),
        reverse=True,
    )[:10]
    high_variance.sort(key=lambda x: x["delta_percent"], reverse=True)

    # Aggregate sentiment buckets — four buckets covering the full range.
    # hostile    : post_sentiment < -0.4     (active opposition)
    # tense      : -0.4 ≤ sentiment < -0.1   (wary, may flip hostile)
    # passive    : -0.1 ≤ sentiment < 0.6    (non-committal to mildly positive)
    # supportive : sentiment ≥ 0.6           (real backing)
    total = len(all_reactions) or 1
    hostile    = sum(1 for r in all_reactions if float(r.get("post_sentiment", 0)) < -0.4)
    tense      = sum(1 for r in all_reactions if -0.4 <= float(r.get("post_sentiment", 0)) < -0.1)
    passive    = sum(1 for r in all_reactions if -0.1 <= float(r.get("post_sentiment", 0)) < 0.6)
    supportive = sum(1 for r in all_reactions if float(r.get("post_sentiment", 0)) >= 0.6)
    volatile   = hostile + tense

    # Per-segment member counts (how many members aggregated into the segment).
    segment_agent_counts: dict[str, int] = {}
    for r in all_reactions:
        if heatmap_type and r.get("agent_type") == heatmap_type and r.get("aggregated_from"):
            segment_agent_counts[r["agent_id"]] = len(r["aggregated_from"])

    segment_heatmap = [
        {
            "segment_id": seg_id,
            "name": info["name"],
            "sentiment": info["sentiment"],
            "stability_level": _segment_stability(info["sentiment"])[0],
            "color": _segment_stability(info["sentiment"])[1],
            "n_agents": segment_agent_counts.get(seg_id, 0),
        }
        for seg_id, info in sentiment_by_segment.items()
    ]

    # Segment-layer summary stats — median + variance so a wall of red doesn't
    # look uniformly catastrophic when segments are genuinely diverging.
    segment_stats: dict = {}
    if segment_heatmap:
        sentiments_only = sorted(d["sentiment"] for d in segment_heatmap)
        n = len(sentiments_only)
        median = sentiments_only[n // 2] if n else 0.0
        mean = sum(sentiments_only) / n if n else 0.0
        variance = (sum((s - mean) ** 2 for s in sentiments_only) / n) if n else 0.0
        segment_stats = {
            "count": n,
            "median": round(median, 3),
            "mean": round(mean, 3),
            "stddev": round(variance ** 0.5, 3),
            "min": round(sentiments_only[0], 3) if n else 0.0,
            "max": round(sentiments_only[-1], 3) if n else 0.0,
            "critical_count": sum(1 for s in sentiments_only if s <= -0.4),
            "stable_count":   sum(1 for s in sentiments_only if s >= 0.05),
        }

    _agg_for_signal = {
        "total_agents": total,
        "hostile": hostile,
        "tense": tense,
        "net_sentiment": sum(float(r.get("post_sentiment", 0)) for r in all_reactions) / total,
    }
    compound_signal = _compound_signal(fault_lines, _agg_for_signal, segment_stats)

    # Non-obvious anomalies the cascade surfaced — feed BOTH the Brief and the
    # narrative so the deliverable says something a newspaper read would miss.
    anomalies_structured = extract_anomalies_structured(all_reactions, segment_heatmap, ctx)
    anomalies = [r["text"] for r in anomalies_structured]

    perspective = (stimulus.get("_perspective") or "").strip()
    levers_block = _extract_actor_levers(agent_map, perspective, all_reactions, ctx)

    recommended_action = _recommend(fault_lines, stimulus, all_reactions, anomalies=anomalies, ctx=ctx)

    narrative = _generate_narrative(
        stimulus, all_reactions, fault_lines, len(fault_lines),
        anomalies=anomalies, levers_block=levers_block, ctx=ctx,
    )

    if narrative.get("action_items"):
        narrative["action_items"] = _tacticalize_action_items(
            narrative["action_items"], stimulus, fault_lines, levers_block=levers_block, ctx=ctx,
        )

    # Opponent move tree — generated only when the caller opts in.
    opponent_move_tree: list[dict] = []
    if stimulus.get("_opponent_tree") and agent_map:
        try:
            from ..analysis.opponent_tree import build_opponent_tree
            _partial = {
                "raw_reactions": all_reactions,
                "fault_lines": fault_lines,
                "stimulus": stimulus,
            }
            opponent_move_tree = build_opponent_tree(_partial, agent_map, ctx=ctx)
        except Exception as _opp_err:
            import sys
            import traceback as _tb
            print(f"[cascade] opponent_tree failed (non-fatal): {_opp_err}\n{_tb.format_exc()}",
                  flush=True, file=sys.stderr)

    aggregate_sentiment_dict = {
        "volatile_percent":   round(volatile    / total * 100),
        "hostile_percent":    round(hostile     / total * 100),
        "tense_percent":      round(tense       / total * 100),
        "passive_percent":    round(passive     / total * 100),
        "supportive_percent": round(supportive  / total * 100),
    }

    try:
        brief_extras = _build_brief_extras(
            stimulus=stimulus,
            all_reactions=all_reactions,
            segment_heatmap=segment_heatmap,
            anomalies=anomalies,
            high_variance=high_variance[:8],
            aggregate_sentiment=aggregate_sentiment_dict,
            narrative=narrative,
            recommended_action=recommended_action,
            agent_map=agent_map,
            levers_block=levers_block,
            ctx=ctx,
        )
    except Exception:
        brief_extras = {
            "headlines_wont_tell": [],
            "segment_flash": {"strongholds": [], "exposed_flanks": []},
            "orphaned_actions": [],
            "sentiment_interpretation": {"volatile_count": 0, "total": 0, "line": ""},
            "strategic_bullets": [],
        }

    try:
        narrative_intelligence = _build_narrative_intelligence(
            stimulus=stimulus,
            all_reactions=all_reactions,
            ctx=ctx,
        )
    except Exception:
        narrative_intelligence = _empty_narrative_intelligence()

    try:
        outcome = _compute_outcome(
            aggregate_sentiment_dict, fault_lines, segment_heatmap,
            high_variance[:8], all_reactions,
        )
    except Exception:
        outcome = {
            "verdict": "CONTESTED", "level": "ELEVATED", "line": "",
            "net_sentiment": 0.0, "fault_line_count": len(fault_lines),
            "segments_critical": 0, "most_volatile_bloc": "",
        }

    headline_stat = (
        {"value": f"{fault_lines[0]['severity_index']}/10", "label": fault_lines[0]["title"]}
        if fault_lines else None
    )

    try:
        closing_case = _build_closing_case(fault_lines, all_reactions, propagation_log)
    except Exception:
        closing_case = None

    report = {
        "simulation_id": simulation_id,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "stimulus": stimulus,
        "event_context": stimulus.get("_event_web_context", ""),
        "event_sources": stimulus.get("_event_web_sources", []),
        "risk_banner": {
            **compound_signal,
            "incident_id": simulation_id,
        },
        "aggregate_sentiment": aggregate_sentiment_dict,
        "outcome": outcome,
        "high_variance_agents": high_variance[:8],
        "fault_lines": fault_lines,
        "sub_threshold_signals": sub_threshold_signals,
        "segment_heatmap": segment_heatmap,
        "recommended_action": recommended_action,
        "narrative": narrative,
        "raw_reactions": all_reactions,
        "propagation_log": propagation_log,
        "key_anomalies": anomalies,
        "key_anomalies_structured": anomalies_structured,
        "segment_stats": segment_stats,
        "opponent_move_tree": opponent_move_tree,
        "brief_extras": brief_extras,
        "narrative_intelligence": narrative_intelligence,
        "headline_stat": headline_stat,
        "closing_case": closing_case,
        "_internal_diagnostics": {
            "parse_failures_suppressed": parse_failure_count,
        },
    }

    # Vertical extension sections (fork hook): a dotted module exposing
    # build_sections(report, ctx) -> dict, appended under "vertical_sections".
    sections_path = ctx.manifest.vertical_report_sections if ctx is not None else ""
    if sections_path:
        try:
            mod = importlib.import_module(sections_path)
            report["vertical_sections"] = mod.build_sections(report, ctx) or {}
        except Exception:
            report["vertical_sections"] = {}
    else:
        report["vertical_sections"] = {}

    # Grounded voice layer — plain-speech bottom line + hedge from the report's
    # real uncertainty signals. Never crash the report over it.
    try:
        from ..engine.voice import build_voice_sim
        report["voice"] = build_voice_sim(report, ctx=ctx)
    except Exception:
        report["voice"] = {}

    return report


def _empty_narrative_intelligence() -> dict:
    return {
        "framings": [],
        "divergence": [],
        "divergence_summary": {"total": 0, "sanitised_count": 0, "by_faction": {}, "top_risk_faction": ""},
        "pull_quotes": [],
        "statement_feed": [],
    }


def _generate_statement_framings(
    statements: list[dict],
    stimulus_text: str,
    issuing_entity_label: str,
    ctx=None,
) -> list[dict] | None:
    """One LLM call to cluster public statements into 3-5 competing framings.
    Returns None on any failure so caller uses the rule-based fallback."""
    try:
        from ..llm.provider import get_llm_response

        lines = "\n".join(
            f'  [{i+1}] {s["agent_name"]} ({s["faction"] or s["action"]}): "{_clip_clean(s["public_statement"], 120)}"'
            for i, s in enumerate(statements[:40])
        )

        entity_label = issuing_entity_label or "a neutral analyst"

        prompt = f"""You are producing this analysis for {entity_label}. A simulation just ran on this stimulus: "{_clip_clean(stimulus_text, 200)}"

Here are public statements from agents across the actor network:
{lines}

Group these statements into 3-5 competing MESSAGING FRAMINGS — the distinct narratives being pushed.
For each framing:
- A short label (2-5 words, all caps)
- The dominant stance in one sentence
- Which faction/group names are pushing it (list from the agent names above)
- Agent count (roughly)
- The single sharpest, most in-character representative quote (verbatim from above, attribution: agent name)

Order the framings by how consequential they are for {entity_label} specifically — the framing that most helps or
most threatens {entity_label}'s position comes first, not just the one with the most agents.

Respond ONLY with valid JSON:
{{"framings": [{{"label": "...", "stance": "...", "faction_names": ["..."], "agent_count": 0, "representative_quote": "...", "representative_agent": "..."}}]}}"""

        raw = get_llm_response(
            prompt,
            system=_domain_role(ctx) + " Respond only with valid JSON.",
            **_report_llm_kwargs(),
        )
        result = parse_llm_json(raw)
        framings = result.get("framings", [])
        if not isinstance(framings, list) or not framings:
            return None
        return framings
    except Exception:
        return None


def _rule_based_framings(reactions: list[dict]) -> list[dict]:
    """Fallback framing: group statements by action type."""
    buckets: dict[str, list[dict]] = {}
    action_labels = {
        "support": "BACKING THE MOVE",
        "amplify": "AMPLIFYING THE SIGNAL",
        "mobilise": "MOBILISING THE BASE",
        "oppose": "PUSHING BACK",
        "defect": "BREAKING RANKS",
        "conditional": "HEDGING",
        "silent": "STAYING SILENT",
    }
    for r in reactions:
        action = r.get("action", "silent")
        stmt = (r.get("public_statement") or "").strip()
        if not stmt:
            continue
        buckets.setdefault(action, []).append(r)

    framings = []
    for action, rxns in sorted(buckets.items(), key=lambda x: -len(x[1])):
        if not rxns:
            continue
        top = max(rxns, key=lambda r: r.get("intensity", 0))
        factions = list({r.get("faction") or r.get("agent_type", "") for r in rxns if r.get("faction") or r.get("agent_type")})[:4]
        framings.append({
            "label": action_labels.get(action, action.upper()),
            "stance": f"{len(rxns)} agent(s) chose to {action}.",
            "faction_names": factions,
            "agent_count": len(rxns),
            "representative_quote": _clip_clean(top.get("public_statement", ""), 200),
            "representative_agent": top.get("agent_name", ""),
        })
    return framings[:5]


def _build_narrative_intelligence(
    stimulus: dict,
    all_reactions: list[dict],
    ctx=None,
) -> dict:
    """Build all four narrative-intelligence sections from agent reactions."""
    issuing_entity_label = (
        stimulus.get("_perspective")
        or stimulus.get("issuing_entity", "the issuing entity")
    ).strip()
    stimulus_text = stimulus.get("text", "")

    # ── 1. Statement feed — all non-empty public statements ──────────────────
    statement_feed = []
    for r in all_reactions:
        stmt = (r.get("public_statement") or "").strip()
        if not stmt:
            continue
        statement_feed.append({
            "agent_id":        r.get("agent_id", ""),
            "agent_name":      r.get("agent_name", ""),
            "agent_type":      r.get("agent_type", ""),
            "tier":            r.get("tier", 0),
            "faction":         r.get("faction", ""),
            "action":          r.get("action", "silent"),
            "sentiment":       round(float(r.get("post_sentiment", 0.0)), 3),
            "public_statement": stmt,
            "has_conflict":    bool(r.get("internal_conflict")),
        })
    statement_feed.sort(key=lambda x: (x["tier"], -float(
        next((r.get("intensity", 0) for r in all_reactions if r.get("agent_id") == x["agent_id"]), 0)
    )))

    # ── 2. Competing framings ─────────────────────────────────────────────────
    # Priority: search-enabled (named) actor types first, then the rest by intensity.
    named_types: set[str] = set()
    if ctx is not None:
        named_types = {
            t for t, cfg in ctx.manifest.agent_types.items() if cfg.search_enabled
        }
    priority_stmts = [s for s in statement_feed if s["agent_type"] in named_types]
    rest_stmts = sorted(
        [s for s in statement_feed if s["agent_type"] not in named_types],
        key=lambda x: -next(
            (float(r.get("intensity", 0)) for r in all_reactions if r.get("agent_id") == x["agent_id"]), 0
        ),
    )[:15]
    framing_candidates = (priority_stmts + rest_stmts)[:40]

    if framing_candidates:
        framings = _generate_statement_framings(framing_candidates, stimulus_text, issuing_entity_label, ctx)
        if framings is None:
            fallback_rxns = [
                r for r in all_reactions
                if (r.get("public_statement") or "").strip()
            ]
            framings = _rule_based_framings(fallback_rxns)
    else:
        framings = []

    # ── 3. Public vs Private divergence ──────────────────────────────────────
    divergence = []
    for r in all_reactions:
        has_conflict   = bool(r.get("internal_conflict"))
        was_sanitised  = bool(r.get("_statement_sanitised"))
        if not has_conflict and not was_sanitised:
            continue
        pub = (r.get("public_statement") or "").strip()
        priv = (r.get("internal_conflict") or "").strip()
        if not pub and not priv:
            continue
        intensity      = float(r.get("intensity", 0.0))
        rebel          = float(r.get("rebel_tendency", 0.1))
        divergence_score = (1.0 if was_sanitised else 0.0) + intensity + rebel
        if was_sanitised:
            risk_label = "suppressed — backchannel exposure"
        elif rebel >= 0.4:
            risk_label = "leak risk"
        else:
            risk_label = "private reservation"
        divergence.append({
            "agent_id":         r.get("agent_id", ""),
            "agent_name":       r.get("agent_name", ""),
            "agent_type":       r.get("agent_type", ""),
            "tier":             r.get("tier", 0),
            "faction":          r.get("faction", ""),
            "public_statement": _clip_clean(pub, 320),
            "internal_conflict": _clip_clean(priv, 280),
            "sanitised":        was_sanitised,
            "intensity":        round(intensity, 2),
            "divergence_score": round(divergence_score, 3),
            "risk_label":       risk_label,
        })
    divergence.sort(key=lambda x: -x["divergence_score"])
    divergence = divergence[:15]

    by_faction: dict[str, int] = {}
    sanitised_count = 0
    for d in divergence:
        p = d.get("faction", "")
        if p:
            by_faction[p] = by_faction.get(p, 0) + 1
        if d["sanitised"]:
            sanitised_count += 1
    top_risk_faction = max(by_faction, key=lambda k: by_faction[k]) if by_faction else ""
    divergence_summary = {
        "total": len(divergence),
        "sanitised_count": sanitised_count,
        "by_faction": by_faction,
        "top_risk_faction": top_risk_faction,
    }

    # ── 4. Pull quotes — top 3-5 in-character statements ─────────────────────
    def _is_specific(stmt: str) -> bool:
        """Heuristic: contains a digit or a likely proper noun."""
        if any(c.isdigit() for c in stmt):
            return True
        words = stmt.split()
        cap_words = [w for w in words if w and w[0].isupper() and len(w) > 2]
        return len(cap_words) >= 2

    candidates = [
        r for r in all_reactions
        if (r.get("public_statement") or "").strip()
        and (r.get("agent_type") in named_types
             or float(r.get("intensity", 0)) >= 0.6)
        and _is_specific((r.get("public_statement") or ""))
    ]
    candidates.sort(key=lambda r: -float(r.get("intensity", 0)))

    seen_factions: set[str] = set()
    seen_stances: set[str] = set()
    pull_quotes = []
    for r in candidates:
        if len(pull_quotes) >= 5:
            break
        faction = r.get("faction", "") or r.get("agent_type", "")
        action = r.get("action", "silent")
        if faction in seen_factions and action in seen_stances:
            continue  # diversify across factions and stances
        seen_factions.add(faction)
        seen_stances.add(action)
        pull_quotes.append({
            "agent_name": r.get("agent_name", ""),
            "faction":    faction,
            "action":     action,
            "quote":      _clip_clean((r.get("public_statement") or "").strip(), 240),
        })

    return {
        "framings":            framings,
        "divergence":          divergence,
        "divergence_summary":  divergence_summary,
        "pull_quotes":         pull_quotes,
        "statement_feed":      statement_feed,
    }


def _signal_is_addressed(subject: str, action_items: list[dict]) -> bool:
    """True if any action_item references this signal's subject."""
    if not subject or not action_items:
        return False
    needle = subject.lower().strip()
    for ai in action_items:
        haystack = " ".join([
            ai.get("target", ""),
            ai.get("action", ""),
            ai.get("rationale", ""),
        ]).lower()
        if needle in haystack:
            return True
    return False


def _extract_signal_subject(signal: str) -> str:
    """Extract the agent/segment/faction name from an anomaly string."""
    m = re.match(r"^[A-Z _\-]+?—\s+(.+?)[\(\s]", signal)
    if m:
        return m.group(1).strip()
    m2 = re.match(r"^[A-Z _\-]+:\s+(.+?)[\s(]", signal)
    if m2:
        return m2.group(1).strip()
    return ""


# Generic rule-based action templates; the manifest's headline_actions map
# overrides/extends these per vertical (keys match anomaly text prefixes).
_DEFAULT_HEADLINE_ACTIONS = {
    "SEGMENT OUTLIER": "commission targeted outreach in this segment before the divergence hardens into opposition.",
    "CROSS-PRESSURE": "privately reassure these actors before the fracture surfaces publicly.",
    "LATENT DISSENT": "open a quiet internal-discipline channel now; {count} conflicted members is a defection risk.",
    "SUPPRESSED SHIFT": "open a backchannel to this actor immediately — the public silence hides a real sentiment swing.",
}


def _generate_brief_implications(
    issuing_entity_label: str,
    anomalies: list[str],
    orphan_subjects: list[str],
    fact_block: str = "",
    levers_block: str = "",
    ctx=None,
) -> dict | None:
    """One batched LLM call for the implication lists. Returns None on any
    failure so the caller falls back to rule-based text."""
    try:
        from ..llm.provider import get_llm_response

        entity = issuing_entity_label or "the issuing entity"

        anomaly_lines = "\n".join(f"  {i+1}. {a}" for i, a in enumerate(anomalies[:5]))
        orphan_lines = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(orphan_subjects[:4]))

        prompt = f"""{_domain_role(ctx)} For each signal below, write ONE concise sentence (max 15 words) stating what {entity} should specifically do with that information. Be concrete — name a mechanism, counterparty, or lever. No generic verbs like "monitor" or "engage". Only name a real lever or person if it appears in the facts below — otherwise describe the mechanism generically rather than inventing a named one.
{fact_block}{levers_block}
ANOMALY SIGNALS (generate one action per item):
{anomaly_lines or "  (none)"}

ORPHANED SIGNALS — not covered by priority actions (generate one action per item):
{orphan_lines or "  (none)"}

Respond ONLY with valid JSON:
{{
  "headline_actions": ["<action for signal 1>", ...],
  "orphan_actions": ["<action for orphan 1>", ...]
}}"""

        raw = get_llm_response(prompt, system="You are a strategy analyst. Respond only with valid JSON.")
        result = parse_llm_json(raw)
        if not isinstance(result.get("headline_actions"), list):
            return None
        return result
    except Exception:
        return None


def _build_brief_extras(
    stimulus: dict,
    all_reactions: list[dict],
    segment_heatmap: list[dict],
    anomalies: list[str],
    high_variance: list[dict],
    aggregate_sentiment: dict,
    narrative: dict,
    recommended_action: dict,
    agent_map: dict | None = None,
    levers_block: str = "",
    ctx=None,
) -> dict:
    """Compute the quick-brief sections. Stored as report['brief_extras']."""
    issuing_entity_label = (stimulus.get("_perspective") or stimulus.get("issuing_entity", "the issuing entity")).strip()
    action_items = (narrative or {}).get("action_items", [])
    total_agents = len(all_reactions)

    # ── 1. WHAT THE HEADLINES WON'T TELL YOU ────────────────────────────────
    orphan_anomaly_subjects = []
    for a in anomalies[:5]:
        subj = _extract_signal_subject(a)
        if subj and not _signal_is_addressed(subj, action_items):
            orphan_anomaly_subjects.append((subj, a))

    orphan_hv_subjects = []
    for hv in high_variance[:8]:
        subj = hv.get("demographic", "")
        if subj and not _signal_is_addressed(subj, action_items):
            orphan_hv_subjects.append((subj, hv))

    all_orphan_subjects = [s for s, _ in orphan_anomaly_subjects] + [s for s, _ in orphan_hv_subjects]

    llm_implications = _generate_brief_implications(
        issuing_entity_label,
        anomalies[:5],
        all_orphan_subjects[:4],
        fact_block=_incumbent_fact(agent_map),
        levers_block=levers_block,
        ctx=ctx,
    )

    # Rule tables: manifest overrides layered over the generic defaults.
    action_table = dict(_DEFAULT_HEADLINE_ACTIONS)
    if ctx is not None:
        action_table.update(ctx.manifest.headline_actions)

    headlines_wont_tell = []
    for i, anomaly in enumerate(anomalies[:5]):
        rb_action = ""
        for prefix, template in action_table.items():
            if anomaly.upper().startswith(prefix.upper()):
                count_m = re.search(r"(\d+)\s+'[^']*'\s+members", anomaly)
                rb_action = template.replace("{count}", count_m.group(1) if count_m else "several")
                rb_action = f"{issuing_entity_label} should {rb_action}"
                break
        if not rb_action:
            rb_action = f"{issuing_entity_label} should investigate this signal and prepare a targeted response."

        llm_action = ""
        if llm_implications and i < len(llm_implications.get("headline_actions", [])):
            llm_action = llm_implications["headline_actions"][i]

        headlines_wont_tell.append({
            "finding": anomaly,
            "action": llm_action or rb_action,
        })

    # ── 2. SEGMENT FLASH ─────────────────────────────────────────────────────
    sorted_desc = sorted(segment_heatmap, key=lambda d: d["sentiment"], reverse=True)
    critical_segments = [d for d in segment_heatmap if d.get("stability_level") == "CRITICAL"]
    critical_segments.sort(key=lambda d: d["sentiment"])  # lowest first

    exposed_flanks_raw = critical_segments[:3]
    exposed_ids = {d["segment_id"] for d in exposed_flanks_raw}
    strongholds_raw = [d for d in sorted_desc if d["segment_id"] not in exposed_ids][:3]

    def _segment_line(d: dict, role: str) -> dict:
        agents_note = f" across {d['n_agents']} members" if d.get("n_agents") else ""
        action = "exposed flank" if role == "flank" else "stronghold to defend"
        return {
            "name": d["name"],
            "sentiment": d["sentiment"],
            "n_agents": d.get("n_agents", 0),
            "stability_level": d.get("stability_level", ""),
            "line": f"{d['name']}: {d['sentiment']:+.2f}{agents_note} — {action}",
        }

    segment_flash = {
        "strongholds": [_segment_line(d, "stronghold") for d in strongholds_raw],
        "exposed_flanks": [_segment_line(d, "flank") for d in exposed_flanks_raw],
    }

    # ── 3. ORPHANED SIGNAL ACTIONS ───────────────────────────────────────────
    orphaned_actions = []
    llm_orphan_actions = (llm_implications or {}).get("orphan_actions", [])
    for idx, (subj, anomaly) in enumerate(orphan_anomaly_subjects[:4]):
        llm_action_text = llm_orphan_actions[idx] if idx < len(llm_orphan_actions) else ""
        rb_action = f"Investigate and act on this signal — no priority action currently addresses {subj}."
        orphaned_actions.append({
            "priority": "SHORT_TERM",
            "target": subj,
            "action": llm_action_text or rb_action,
            "rationale": "Surfaced by the cascade but absent from the current priority actions.",
        })

    remaining = 4 - len(orphaned_actions)
    for subj, hv in orphan_hv_subjects[:remaining]:
        trend = hv.get("trend", "shift")
        pct = hv.get("delta_percent", 0)
        orphaned_actions.append({
            "priority": "SHORT_TERM",
            "target": subj,
            "action": f"Address the {pct}% sentiment {trend} in {subj} — this agent shifted significantly but no action targets them.",
            "rationale": "High-variance agent not covered by existing priority actions.",
        })

    # ── 4. NETWORK SENTIMENT INTERPRETATION ──────────────────────────────────
    volatile_pct = aggregate_sentiment.get("volatile_percent", 0)
    volatile_count = round(volatile_pct / 100 * total_agents)
    interpretation_line = (
        f"{volatile_count} of {total_agents} agents are hostile or tense. "
        f"If they tip fully hostile, {issuing_entity_label} loses narrative control of this stimulus "
        f"and rivals capture the framing."
    )
    sentiment_interpretation = {
        "volatile_count": volatile_count,
        "total": total_agents,
        "line": interpretation_line,
    }

    # ── 5. STRATEGIC SUMMARY REFORMAT ────────────────────────────────────────
    description = (recommended_action or {}).get("description", "")
    strategic_bullets = _split_into_bullets(description)[:6]

    return {
        "headlines_wont_tell": headlines_wont_tell,
        "segment_flash": segment_flash,
        "orphaned_actions": orphaned_actions,
        "sentiment_interpretation": sentiment_interpretation,
        "strategic_bullets": strategic_bullets,
    }


def _compute_outcome(
    aggregate_sentiment: dict,
    fault_lines: list[dict],
    segment_heatmap: list[dict],
    high_variance: list[dict],
    all_reactions: list[dict],
) -> dict:
    """Deterministic, LLM-free read on what the simulation DID — feeds the
    quick-brief Outcome block (verdict + sentiment bar + metrics)."""
    supp    = int(aggregate_sentiment.get("supportive_percent", 0))
    tense   = int(aggregate_sentiment.get("tense_percent", 0))
    hostile = int(aggregate_sentiment.get("hostile_percent", 0))
    opp = tense + hostile

    critical_faults = sum(1 for fl in fault_lines if fl.get("severity") == "CRITICAL")

    if opp >= 50 and critical_faults >= 1:
        verdict, level = "BACKFIRES", "CRITICAL"
    elif supp >= 25 and opp >= 35:
        verdict, level = "SPLITS THE NETWORK", "HIGH"
    elif supp >= 50 and critical_faults == 0:
        verdict, level = "HOLDS", "LOW"
    else:
        verdict, level = "CONTESTED", "ELEVATED"

    posts = [float(r.get("post_sentiment", 0)) for r in all_reactions]
    net_sentiment = round(sum(posts) / len(posts), 2) if posts else 0.0

    segments_critical = sum(
        1 for d in segment_heatmap if d.get("stability_level") == "CRITICAL"
    )

    most_volatile_bloc = ""
    if high_variance:
        hv = high_variance[0]
        most_volatile_bloc = hv.get("demographic") or hv.get("agent_name") or ""

    line = (
        f"{supp}% back it · {opp}% turn against · "
        f"{critical_faults} critical fault line{'s' if critical_faults != 1 else ''}"
    )

    return {
        "verdict": verdict,
        "level": level,
        "line": line,
        "net_sentiment": net_sentiment,
        "fault_line_count": len(fault_lines),
        "segments_critical": segments_critical,
        "most_volatile_bloc": most_volatile_bloc,
    }


def _generate_narrative(
    stimulus: dict,
    reactions: list[dict],
    fault_lines: list[dict],
    fault_lines_count: int,
    anomalies: list[str] | None = None,
    levers_block: str = "",
    ctx=None,
) -> dict:
    """Call the LLM once post-simulation to generate narrative analysis."""
    from ..llm.provider import get_llm_response

    def _clean(s: str) -> str:
        return s.replace('"', "'").replace('`', "'").replace('\n', ' ').strip()

    reaction_lines = []
    for r in reactions:
        sentiment_desc = _sentiment_phrase(
            float(r.get("pre_sentiment", 0)), float(r.get("post_sentiment", 0))
        )
        line = (
            f"- {r['agent_name']} ({r['agent_type']}, Tier {r['tier']}): "
            f"action={r.get('action','silent')}, "
            f"sentiment {sentiment_desc}, "
            f"reason: {_clean(str(r.get('reason', '')))[:100]}"
        )
        # Sanitised agents' public_statement is a generic deflection — surface
        # their REAL view so the narrative LLM knows what they actually think.
        if r.get("_statement_sanitised") and r.get("internal_conflict"):
            private_view = _clean(str(r["internal_conflict"]))[:120]
            line += f" | PRIVATELY: {private_view}"
        reaction_lines.append(line)
    reactions_summary = "\n".join(reaction_lines)

    fault_summary = "\n".join(
        f"- {fl['title']} ({fl['severity']} severity, triggered by {fl.get('triggered_by_agent', 'unknown')}): "
        f"{fl.get('description', '')[:80]}"
        for fl in fault_lines
    ) or "None detected."

    perspective = (stimulus.get("_perspective") or "").strip()
    analyst_role = _domain_role(ctx, perspective)
    action_items_focus = (
        f"modeled scenarios relevant to {perspective}'s strategic position"
        if perspective else
        "modeled scenarios relevant to the issuing entity's strategic position"
    )

    anomaly_block = ""
    if anomalies:
        anomaly_block = (
            "\nKEY ANOMALIES THE CASCADE SURFACED (use these to anchor the overview and action_items "
            "— they are signals only this simulation reveals, not what a newspaper would headline):\n"
            + "\n".join(f"  • {a}" for a in anomalies)
            + "\n"
        )

    prompt = f"""{analyst_role} A simulation has just completed.

STIMULUS: "{stimulus.get('text', '')}"
Issued by: {stimulus.get('issuing_entity', '')} | Scope: {stimulus.get('scope', '')}
Active fault lines: {fault_lines_count}

AGENT REACTIONS SUMMARY:
{reactions_summary}

FAULT LINES DETECTED:
{fault_summary}
{anomaly_block}{levers_block}
Respond ONLY with a valid JSON object with exactly these keys:

"overview": A 3-4 sentence narrative overview of how this stimulus cascaded through the actor network. Write as a decision briefing note — direct, analytical, no fluff.

"entity_summaries": An array of AT MOST 15 objects — the 15 most significant agent reactions (highest intensity / most consequential; skip purely silent/passive ones). Do not exceed 15 even if more agents reacted significantly — prioritise. Each object:
  - "name": agent name
  - "type": agent type
  - "action": the action taken
  - "explanation": 2-3 sentences explaining WHY this entity is in the state it is — their historical position, what specifically in the stimulus triggered them, and what it means strategically.

"action_items": An array of 4-6 {action_items_focus}. These are the most important part of the report and MUST be decision-grade.

HARD RULES for every action item:
  - Every item MUST tie to a specific signal: set "answers" to the EXACT title of one fault line above, or a short reference to one KEY ANOMALY above. Do not invent a target signal — if a candidate scenario cannot be tied to a listed fault line or anomaly, drop it.
  - Do NOT restate a fault line or an agent's stated reasoning as an item. Restating a problem is not a scenario — "action" must describe a NEW modeled development, phrased conditionally.
  - Do NOT instruct the reader to direct, task, command, or deploy any real organization or person. Real names appear only as the subject of a modeled "if" clause — never as something the reader is told to command.
  - Name a concrete lever, mechanism, forum, or counterparty as the SUBJECT of the projection.
  - Set "lever" to a real named lever/person/alliance/rival-weakness drawn from LEVERS AVAILABLE. Do NOT invent levers that do not appear in LEVERS AVAILABLE. Use "procedural" only when the scenario genuinely involves no named lever.
  - The scenario must either (a) project how the fault line named in "answers" would be NEUTRALISED under a specific modeled condition, or (b) project how the anomaly named in "answers" would be EXPLOITED under a specific modeled condition — phrased as a conditional projection, not a description of the signal and not a command.
  - Two different items must not be the same scenario reworded, and must not share the same "answers". No vague verbs ("monitor", "engage", "address", "consider") unless paired with a concrete instrument and counterparty.

Each object:
  - "priority": "IMMEDIATE" | "SHORT_TERM" | "LONG_TERM"
  - "answers": the exact fault-line title or a short KEY ANOMALY reference this scenario addresses (drawn from the lists above)
  - "target": which agent/group/segment this scenario concerns
  - "lever": the specific named lever the scenario turns on (from LEVERS AVAILABLE), or "procedural"
  - "action": one sentence in conditional form — "If {{lever/actor}} is activated, the model projects {{outcome}}" (a projection, not an instruction)
  - "rationale": one sentence — why the model weights this scenario: the projected shift (who moves, what changes). Do NOT cite numeric scores; frame as what the model shows, not as advice.
  - "cost_of_inaction": one sentence — what the model projects if this scenario is not accounted for: which cleavage hardens, who defects, or what a rival gains. Do NOT cite numeric scores; frame as a projection, not a warning to act.

Do not include any text outside the JSON."""

    system_msg = _domain_role(ctx, perspective) + " Respond only with valid JSON."

    raw = ""
    try:
        raw = get_llm_response(prompt, system=system_msg, max_tokens=8192, **_report_llm_kwargs())
        result = parse_llm_json(raw)
        if not all(k in result for k in ("overview", "entity_summaries", "action_items")):
            raise ValueError("Missing required keys in narrative response")
        return result
    except Exception as _narrative_err:
        import sys
        import traceback as _tb
        # stderr, not stdout — the CLI's --json mode owns stdout.
        print(
            f"[cascade] _generate_narrative failed (falling back to generic overview): "
            f"{_narrative_err}\n{_tb.format_exc()}\n"
            f"--- raw LLM response ({len(raw)} chars) ---\n{raw}\n--- end raw response ---",
            flush=True,
            file=sys.stderr,
        )
        # Structured fallback so the report still works.
        return {
            "overview": f"{fault_lines_count} fault line(s) detected across the agent network. Full narrative unavailable — review fault lines and agent reactions directly.",
            "entity_summaries": [
                {
                    "name": r["agent_name"],
                    "type": r["agent_type"],
                    "action": r.get("action", "silent"),
                    "explanation": r.get("reason", "No analysis available."),
                }
                for r in reactions if r.get("action") not in ("silent", None)
            ][:10],
            "action_items": (
                [
                    {
                        "priority": "IMMEDIATE" if fl.get("severity_index", 0) >= 7 else "SHORT_TERM",
                        "answers": fl["title"],
                        "target": fl.get("triggered_by_agent") or "Affected bloc",
                        "lever": fl.get("triggered_by_agent") or "procedural",
                        "action": (
                            f"If a trusted intermediary from {fl.get('triggered_by_agent') or 'the affected bloc'} "
                            f"signals a concrete concession on the '{fl['title']}' cleavage, the model projects "
                            f"this cleavage is less likely to harden into organised opposition."
                        ),
                        "rationale": (
                            f"The model weights this because the '{fl['title']}' fault line is already active "
                            f"at {fl['severity']} severity — an early modeled signal projects to pre-empt "
                            f"rivals claiming the same ground first."
                        ),
                        "cost_of_inaction": (
                            f"The model projects that, left unaddressed, the '{fl['title']}' cleavage hardens "
                            f"into organised opposition and a rival claims the ground first."
                        ),
                    }
                    for fl in fault_lines[:4]
                ] + (
                    [{
                        "priority": "IMMEDIATE",
                        "answers": anomalies[0],
                        "target": "Internal strategy team",
                        "lever": "procedural",
                        "action": f"The model surfaces a signal — {anomalies[0]} — not yet visible to rivals.",
                        "rationale": "This anomaly was only surfaced by the cascade and is not yet visible to rivals — the model projects a first-mover window is open.",
                        "cost_of_inaction": "The model projects that if a rival spots the same signal first, the first-mover window closes and the signal is turned against the issuing entity.",
                    }]
                    if anomalies else []
                )
            )[:5] or [{"priority": "LONG_TERM", "answers": "No significant fault lines", "target": "All segments", "lever": "procedural", "action": "If segment-level stakeholder contact is made within 72 hours, the model projects any delayed backlash is more likely to surface before it organises.", "rationale": "No significant fault lines detected; the model projects passive agents may defect quietly — direct contact reduces the chance of surprise mobilisation.", "cost_of_inaction": "The model projects a delayed backlash could organise unseen and surface after it is too late to contain."}],
        }


def _tacticalize_action_items(
    action_items: list[dict],
    stimulus: dict,
    fault_lines: list[dict],
    levers_block: str = "",
    ctx=None,
) -> list[dict]:
    """Rewrite LLM-generated action items into structured tactical briefs.
    Each item gains: lever, channel, timing alongside the existing keys.
    On any failure the original items are returned unchanged."""
    from ..llm.provider import get_llm_response

    perspective = (stimulus.get("_perspective") or "").strip()
    actor_label = perspective if perspective else stimulus.get("issuing_entity", "the issuing entity")

    items_block = "\n".join(
        f"{i+1}. [{ai.get('priority','?')}] Answers: {ai.get('answers','')} | "
        f"Target: {ai.get('target','')} | Lever: {ai.get('lever','')} | "
        f"Action: {ai.get('action','')} | Rationale: {ai.get('rationale','')} | "
        f"Cost of inaction: {ai.get('cost_of_inaction','')}"
        for i, ai in enumerate(action_items)
    )
    fault_block = " · ".join(
        f"{fl['title']} ({fl['severity']})" for fl in fault_lines[:4]
    ) or "none"

    prompt = f"""{_domain_role(ctx)} Rewrite the following action items as structured, decision-grade scenario briefs for {actor_label} to consider.

STIMULUS: "{stimulus.get('text', '')}"
FAULT LINES: {fault_block}
{levers_block}
ACTION ITEMS TO REWRITE:
{items_block}

Sharpen each item; do NOT restate it. If an item merely describes a problem or an agent's view, REPLACE it with the concrete conditional scenario the model projects. Two items must not collapse into the same scenario. Preserve each item's "answers" (the fault line / anomaly it addresses) exactly.

Strongly prefer naming a real lever from LEVERS AVAILABLE — but ONLY as the subject of a modeled "if" clause, never as an instruction. Do NOT instruct the reader to direct, task, command, or deploy any real organization or person; real names appear only as modeled actors whose behavior the simulation projects. Do not invent names that are not in LEVERS AVAILABLE.

For EACH action item, respond with a JSON object in this exact structure:
  "priority": keep the original value exactly
  "answers": keep the original value exactly (the fault line / anomaly this scenario addresses)
  "target": keep the original value exactly
  "lever": the specific named lever the scenario turns on (from LEVERS AVAILABLE), or keep the original; do NOT invent names
  "action": one crisp sentence in conditional form — "If {{actor}} activates {{lever}}, the model projects {{outcome}}" (not an instruction; a projection)
  "channel": the specific channel or forum through which this modeled scenario would play out (e.g. "public announcement", "internal memo", "backchannel call to leadership", "coalition coordination meeting", "media briefing")
  "rationale": one sentence — why the model weights this scenario (the projected payoff: who moves, what shifts); do NOT cite numeric scores; frame as what the model shows, not as advice
  "cost_of_inaction": one sentence — what the model projects if this scenario is not accounted for; do NOT cite numeric scores; frame as a projection, not a warning to act
  "timing": "IMMEDIATE" | "72H" | "SHORT_TERM" | "LONG_TERM"

Respond ONLY with a JSON array of {len(action_items)} objects. No text outside the JSON."""

    system_msg = _domain_role(ctx, perspective) + " Respond only with valid JSON."

    try:
        raw = get_llm_response(prompt, system=system_msg, **_report_llm_kwargs())
        raw = raw.strip()
        m = re.search(r'\[[\s\S]*\]', raw)
        if m:
            raw = m.group(0)
        result = json.loads(raw)
        if not isinstance(result, list) or len(result) == 0:
            return action_items
        merged = []
        for orig, new in zip(action_items, result):
            item = dict(orig)
            for key in ("action", "channel", "rationale", "timing", "lever", "cost_of_inaction"):
                if new.get(key):
                    item[key] = new[key]
            merged.append(item)
        return merged
    except Exception:
        return action_items


def _recommend(
    fault_lines: list[dict],
    stimulus: dict,
    reactions: list[dict] | None = None,
    anomalies: list[str] | None = None,
    ctx=None,
) -> dict:
    """Generate a simulation-specific strategic summary using the LLM."""
    from ..llm.provider import get_llm_response

    if not fault_lines:
        return {
            "title": "NO SIGNIFICANT FAULT LINES DETECTED",
            "description": (
                f"The stimulus '{stimulus.get('text', '')[:100]}' did not trigger significant fault lines "
                "across the agent network. Passive and silent agents may react with a 48-72 hour delay — "
                "monitor segment-level sentiment for secondary effects, particularly in groups with high "
                "sensitivity tags. The issuing entity holds a strong position to proceed."
            ),
            "action_code": "MONITOR_PASSIVE",
        }

    critical = [f for f in fault_lines if f["severity"] in ("CRITICAL", "HIGH")]
    fault_summary = "\n".join(
        f"- {fl['title']} ({fl['severity']} severity): {fl['description'][:100]}"
        for fl in fault_lines[:5]
    )

    oppose_agents = [r for r in (reactions or []) if r.get("action") in ("oppose", "defect", "mobilise")]
    support_agents = [r for r in (reactions or []) if r.get("action") in ("support", "amplify")]
    oppose_names = ", ".join(r["agent_name"] for r in oppose_agents[:5])
    support_names = ", ".join(r["agent_name"] for r in support_agents[:5])

    perspective = (stimulus.get("_perspective") or "").strip()
    strategist_role = _domain_role(ctx, perspective)
    directive_subject = perspective or "the issuing entity"

    anomaly_block = ""
    if anomalies:
        anomaly_block = (
            "\nKEY ANOMALIES THE SIMULATION SURFACED (not in the headlines — build your "
            "summary around these, not around the obvious take):\n"
            + "\n".join(f"  • {a}" for a in anomalies)
            + "\n"
        )

    prompt = f"""{strategist_role}
A simulation has completed. Write a sharp, specific Strategic Summary — 2-3 sentences that name the actual fault lines,
name the actual agents in opposition, and project one concrete modeled scenario relevant to {directive_subject}.
Do not be generic. Reference the specific stimulus, the specific fault lines, and the specific actors.
Where possible, anchor the summary in one of the KEY ANOMALIES below — these are signals only the cascade
revealed, and surfacing them is what differentiates this analysis from an obvious read.

Do NOT instruct {directive_subject} to direct, task, command, or deploy any real organization or person. Frame
the summary as what the model projects — a conditional scenario, not an order. Real names appear only as
modeled actors whose behavior the simulation projects.

STIMULUS: "{stimulus.get('text', '')}"
ISSUED BY: {stimulus.get('issuing_entity', '')} | SCOPE: {stimulus.get('scope', '')}
FAULT LINES:
{fault_summary}
OPPOSING ACTORS: {oppose_names or 'none significant'}
SUPPORTING ACTORS: {support_names or 'none significant'}
{anomaly_block}
Respond ONLY with a JSON object with two keys:
"title": A 6-10 word title naming the modeled scenario, not an imperative command
"description": 2-3 sentences. Be direct and analytically specific to this simulation's output, framed as a projection."""

    system_msg = _domain_role(ctx, perspective) + " Respond only with valid JSON."

    try:
        raw = get_llm_response(prompt, system=system_msg, **_report_llm_kwargs())
        result = parse_llm_json(raw)
        title = str(result.get("title", "")).strip().upper() or f"MODELED SCENARIO — {len(critical)} HIGH-INTENSITY FAULT LINE(S)"
        description = str(result.get("description", "")).strip()
        if not description:
            raise ValueError("Empty description")
        return {"title": title, "description": description, "action_code": "LLM_STRATEGIC_SUMMARY"}
    except Exception:
        # Specific fallback that names real fault lines rather than generic text.
        top = fault_lines[0]
        return {
            "title": f"{top['title']} SCENARIO — {len(critical)} HIGH-RISK FAULT LINE(S)",
            "description": (
                f"The stimulus has activated {len(fault_lines)} fault line(s), with '{top['title']}' "
                f"as the primary {top['severity'].lower()} risk. "
                f"{('Opposing actors include: ' + oppose_names + '. ') if oppose_names else ''}"
                f"The model projects that if the {top['title'].lower()} cleavage is engaged through targeted "
                f"outreach, this risk is more likely to be neutralised before full implementation."
            ),
            "action_code": "DEPLOY_MITIGATION_V1",
        }


def regenerate_with_lens(result: dict, perspective: str | None, ctx=None) -> dict:
    """Rebuild narrative + recommended_action of an existing report under a new
    lens, reusing stored cascade data. Does NOT re-run the cascade."""
    stimulus = {**result.get("stimulus", {}), "_perspective": perspective}
    reactions   = result.get("raw_reactions", [])
    fault_lines = result.get("fault_lines", [])
    heatmap     = result.get("segment_heatmap", [])
    anomalies_structured = extract_anomalies_structured(reactions, heatmap, ctx)
    anomalies   = [r["text"] for r in anomalies_structured]
    narrative   = _generate_narrative(stimulus, reactions, fault_lines, len(fault_lines), anomalies=anomalies, ctx=ctx)
    recommended = _recommend(fault_lines, stimulus, reactions, anomalies=anomalies, ctx=ctx)

    try:
        ni = _build_narrative_intelligence(stimulus=stimulus, all_reactions=reactions, ctx=ctx)
    except Exception:
        ni = result.get("narrative_intelligence") or _empty_narrative_intelligence()

    try:
        brief_extras = _build_brief_extras(
            stimulus=stimulus,
            all_reactions=reactions,
            segment_heatmap=heatmap,
            anomalies=anomalies,
            high_variance=result.get("high_variance_agents", [])[:8],
            aggregate_sentiment=result.get("aggregate_sentiment", {}),
            narrative=narrative,
            recommended_action=recommended,
            agent_map=None,
            levers_block="",
            ctx=ctx,
        )
    except Exception:
        brief_extras = result.get("brief_extras") or {}

    new_result = dict(result)
    new_result["stimulus"]                = stimulus
    new_result["narrative"]               = narrative
    new_result["recommended_action"]      = recommended
    new_result["key_anomalies"]            = anomalies
    new_result["key_anomalies_structured"] = anomalies_structured
    new_result["narrative_intelligence"]   = ni
    new_result["brief_extras"]            = brief_extras
    new_result["_lens"]                   = perspective or "Neutral analyst"

    # Rebuild voice too — relensed reports should carry a fresh voice block.
    try:
        from ..engine.voice import build_voice_sim
        new_result["voice"] = build_voice_sim(new_result, ctx=ctx)
    except Exception:
        pass  # keep whatever voice block the stored report already had

    return new_result
