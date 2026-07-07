from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from cascade.api.deps import get_vertical
from cascade.api.schemas import (
    AgentDetailResponse, AgentListResponse,
    AgentsGraphResponse, SeedSummaryResponse, TierCountsResponse,
)
from cascade.api.services import agent_service, sim_service as svc
from cascade.engine.engine import load_agents

router = APIRouter()

# Deterministic per-type node palette (cycled in manifest type order).
_TYPE_PALETTE = ["#cfbcff", "#E85D24", "#e7c365", "#3B8BD4", "#FF6B9D", "#4ECDC4", "#95E1D3", "#F2A65A"]


def _tier_key(t: float) -> str:
    """Normalize a tier to its JSON object key: whole tiers as '1', fractional
    tiers as-is ('2.5'). JSON keys are always strings."""
    return str(int(t)) if float(t).is_integer() else str(t)


def _type_colors(ctx) -> dict[str, str]:
    return {
        t: _TYPE_PALETTE[i % len(_TYPE_PALETTE)]
        for i, t in enumerate(ctx.manifest.agent_types)
    }


def _agent_ctx_line(agent, ctx) -> str:
    """Short context string for list rows: the type's declared reaction-context
    attributes (or faction), joined."""
    cfg = ctx.type_config(agent.type)
    parts = []
    for attr in (cfg.reaction_context_attrs or [])[:2]:
        v = agent.attributes.get(attr)
        if v:
            parts.append(str(v))
    if not parts and cfg.faction_key:
        v = agent.attributes.get(cfg.faction_key)
        if v:
            parts.append(str(v))
    return " · ".join(parts)


@router.get("/api/agents/tier_counts", response_model=TierCountsResponse)
def get_tier_counts(ctx=Depends(get_vertical)) -> dict:
    agents = load_agents(ctx)
    counts: dict[str, int] = {}
    for a in agents:
        if a.tier in ctx.tier_names:
            k = _tier_key(a.tier)
            counts[k] = counts.get(k, 0) + 1
    return {"counts": counts, "total": sum(counts.values())}


@router.get("/api/agents/list", response_model=AgentListResponse)
def get_agents_list(ctx=Depends(get_vertical)) -> dict:
    agents = load_agents(ctx)
    result = [
        {"id": a.id, "name": a.name, "type": a.type, "tier": a.tier,
         "ctx": _agent_ctx_line(a, ctx)}
        for a in agents
    ]
    return {"agents": result}


@router.get("/api/agents/seed-summary", response_model=SeedSummaryResponse)
def get_seed_summary(ctx=Depends(get_vertical)) -> dict:
    """Seed roster overview: per-tier counts + names, faction membership for
    faction-keyed types, and a dock list of the named (non-bulk) agents."""
    agents = load_agents(ctx)
    faction_counts: dict[str, int] = {}
    agent_faction: dict[str, str] = {}
    tier_counts: dict[float, int] = {}
    dock_agents: list[dict] = []

    # The most numerous type is treated as the "bulk" layer (kept out of the
    # dock list, mirroring how a bulk representative layer is treated).
    type_totals: dict[str, int] = {}
    for a in agents:
        type_totals[a.type] = type_totals.get(a.type, 0) + 1
    bulk_type = max(type_totals, key=type_totals.get) if type_totals else ""

    for a in agents:
        t = a.tier
        if t in ctx.tier_names:
            tier_counts[t] = tier_counts.get(t, 0) + 1

        cfg = ctx.type_config(a.type)
        if cfg.faction_key:
            faction = str(a.attributes.get(cfg.faction_key, "")).strip()
            if faction:
                agent_faction[a.id] = faction
                faction_counts[faction] = faction_counts.get(faction, 0) + 1

        if a.type != bulk_type or type_totals.get(a.type, 0) <= 12:
            attrs = a.attributes or {}
            desc_parts = [
                str(v) for k, v in list(attrs.items())[:3]
                if isinstance(v, (str, int, float)) and str(v).strip()
            ][:2]
            dock_agents.append({
                "id": a.id, "name": a.name, "type": a.type, "tier": t,
                "tier_label": ctx.tier_display(t),
                "short_desc": " · ".join(desc_parts) or a.name,
            })

    tier_counts_out = {_tier_key(t): c for t, c in tier_counts.items()}
    tier_names_out = {_tier_key(t): ctx.tier_display(t) for t in sorted(tier_counts.keys())}
    return {
        "faction_counts": faction_counts, "agent_faction": agent_faction,
        "tier_counts": tier_counts_out, "tier_names": tier_names_out,
        "dock_agents": dock_agents,
        "total_agents": sum(tier_counts.values()),
        "bulk_type": bulk_type, "bulk_count": type_totals.get(bulk_type, 0),
    }


@router.get("/api/agents", response_model=AgentsGraphResponse)
def get_agents(ctx=Depends(get_vertical)) -> dict:
    agents = load_agents(ctx)
    colors = _type_colors(ctx)
    tier_ids = sorted(ctx.tier_names)
    nodes = []
    for a in agents:
        # Higher tiers render slightly smaller; influence weight adds size.
        tier_rank = tier_ids.index(a.tier) if a.tier in tier_ids else len(tier_ids)
        tier_size = max(5, 14 - 2 * tier_rank)
        node_size = max(3, tier_size + int(a.influence_weight * 6))
        cfg = ctx.type_config(a.type)
        faction = str(a.attributes.get(cfg.faction_key, "")) if cfg.faction_key else ""
        nodes.append({
            "id": a.id, "name": a.name, "type": a.type.upper(), "tier": a.tier,
            "current_sentiment": round(a.current_sentiment, 3),
            "rebel_tendency": round(a.rebel_tendency, 2),
            "influence_weight": round(a.influence_weight, 2),
            "color": colors.get(a.type, "#888"), "size": node_size,
            "faction": faction, "loyalty_scores": a.loyalty_scores,
            "sensitivity_tags": a.sensitivity_tags[:5],
            "dossier": agent_service.build_dossier(a, ctx),
        })
    return {"graph": {"nodes": nodes}, "total_agents": len(agents)}


@router.get("/api/agents/{agent_id}", response_model=AgentDetailResponse)
def get_agent(agent_id: str, ctx=Depends(get_vertical)) -> dict:
    agents = load_agents(ctx)
    agent_map = {a.id: a for a in agents}
    a = agent_map.get(agent_id)
    if not a:
        raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' not found")
    loyalty_pct = int(max(a.loyalty_scores.values()) * 100) if a.loyalty_scores else 50
    rebel_pct = int(a.rebel_tendency * 100)
    influence_pct = int(a.influence_weight * 100)

    history = []
    for sim in sorted(svc.simulations.values(), key=lambda x: x["created_at"], reverse=True):
        if sim["status"] == "complete" and sim.get("result"):
            for r in sim["result"].get("raw_reactions", []):
                if r.get("agent_id") == agent_id:
                    history.append({
                        "simulation_id": sim["id"],
                        "stimulus_text": sim["stimulus"].get("text", "")[:80],
                        "action": r.get("action"),
                        "sentiment_delta": r.get("sentiment_delta"),
                        "post_sentiment": r.get("post_sentiment"),
                        "fault_line": r.get("fault_line"),
                        "thought_chain": r.get("thought_chain", []),
                        "public_statement": r.get("public_statement", ""),
                    })

    return {
        "agent": {
            "id": a.id, "name": a.name, "type": a.type.upper(), "tier": a.tier,
            "tier_name": ctx.tier_display(a.tier),
            "attributes": a.attributes, "sensitivity_nodes": a.sensitivity_tags,
            "current_sentiment": round(a.current_sentiment, 3),
            "historical_profile": a.historical_profile,
            "behavioral_traits": a.behavioral_traits,
            "psychographics": {
                "loyalty_percent": loyalty_pct,
                "rebel_tendency_percent": rebel_pct,
                "influence_percent": influence_pct,
            },
            "loyalty_scores": a.loyalty_scores, "influence_edges": a.influence_edges,
            "influence_weight": a.influence_weight,
            "simulation_reaction_history": history[:10],
            "dossier": agent_service.build_dossier(a, ctx),
        }
    }
