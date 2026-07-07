from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from cascade.api.deps import get_vertical
from cascade.api.schemas import DevEvaluateRequest, DevEvaluateResponse
from cascade.engine.engine import load_agents

router = APIRouter()


@router.post("/api/dev/evaluate-agent", response_model=DevEvaluateResponse)
def dev_evaluate_agent(req: DevEvaluateRequest, ctx=Depends(get_vertical)) -> dict:
    from cascade.engine.engine import _evaluate_agent
    from cascade.llm import cost_tracker
    from cascade.llm.tools import fetch_event_context

    agents = load_agents(ctx)
    agent = next((a for a in agents if a.id == req.agent_id), None)
    if not agent:
        raise HTTPException(status_code=404, detail=f"Agent '{req.agent_id}' not found in active seed.")

    agent_map = {a.id: a for a in agents}
    issuer_id = ctx.issuers.resolve(req.issuing_entity) if req.issuing_entity else ""

    stimulus = {
        "type": "policy",
        "text": req.scenario_directive,
        "issuing_entity": req.issuing_entity,
        "_issuing_entity_id": issuer_id,
        "scope": req.scope,
        "scenario_context": req.scenario_context or "",
    }
    context: dict = {
        "tier_reactions": {t: [] for t in sorted(ctx.tier_names)},
    }

    # Optionally fetch the event background briefing (same pipeline as full simulations)
    event_ctx: dict = {}
    if req.fetch_event_briefing:
        try:
            event_ctx = fetch_event_context(ctx, stimulus)
            stimulus["_event_web_context"] = event_ctx.get("briefing", "")
            stimulus["_event_web_sources"] = event_ctx.get("sources", [])
        except Exception:
            stimulus["_event_web_context"] = ""
            stimulus["_event_web_sources"] = []

    prompt_text = agent.build_evaluation_prompt(stimulus, web_context="")

    usage_log: list[dict] = []
    with cost_tracker.track_usage() as usage_log:
        reaction = _evaluate_agent(
            agent, stimulus, context, agent_map,
            event_queue=None,
            use_web_search=req.use_web_search,
        )

    llm_usage: dict = {}
    if usage_log:
        entry = usage_log[-1]
        llm_usage = {
            "provider": entry.get("provider"),
            "model": entry.get("model"),
            "prompt_tokens": entry.get("prompt_tokens", 0),
            "completion_tokens": entry.get("completion_tokens", 0),
            "total_tokens": entry.get("total_tokens", 0),
            "latency_ms": entry.get("latency_ms", 0),
            "cost_usd": entry.get("cost_usd", 0.0),
        }

    # Rebuild prompt with actual web_context so the displayed prompt matches reality
    if req.use_web_search and reaction.get("web_context"):
        prompt_text = agent.build_evaluation_prompt(stimulus, web_context=reaction.get("web_context", ""))

    return {
        "agent": {"id": agent.id, "name": agent.name, "type": agent.type, "tier": agent.tier},
        "prompt": prompt_text,
        "reaction": {k: v for k, v in reaction.items() if not k.startswith("_")},
        "llm_usage": llm_usage or None,
        "event_briefing": event_ctx.get("briefing", ""),
        "event_sources": event_ctx.get("sources", []),
        "event_queries": event_ctx.get("queries", []),
    }
