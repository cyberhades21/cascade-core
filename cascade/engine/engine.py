"""Simulation engine — orchestrates the tier-by-tier cascade with streaming events.

Everything domain-specific comes from the ``VerticalContext``: agent taxonomy,
tier names, temperatures, faction grouping, search enablement, aggregation
strategy, and prompt language. The engine owns only the mechanics — chunked
parallel evaluation, peer visibility, propagation, negotiation, memory, and
usage tracking.
"""

from __future__ import annotations

import contextvars
import json
import os
import queue
import re
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from ..agents.base import Agent, _soft_saturate
from ..core.memory import load_memory, save_reaction
from ..llm import cost_tracker
from ..llm.provider import get_llm_response
from ..ml.consistency import flag_reaction
from ..vertical.context import VerticalContext, get_vertical
from .propagation import propagate


def load_agents(ctx: VerticalContext, seed_file: str | None = None) -> list[Agent]:
    """Load agents from the vertical's seed (or an explicit override path).

    Seed types not declared in the manifest still load — they run on the
    generic template fallback — but are warned about so a typo'd type name
    doesn't silently lose its hand-tuned templates.
    """
    if seed_file:
        from pathlib import Path
        raw = json.loads(Path(seed_file).read_text(encoding="utf-8"))
    else:
        raw = ctx.load_seed()

    agents: list[Agent] = []
    unknown: set[str] = set()
    for entry in raw:
        if not ctx.known_type(entry.get("type", "")):
            unknown.add(entry.get("type", "?"))
        agents.append(Agent.from_dict(entry, ctx))
    if unknown:
        print(
            f"[cascade] warning: seed contains agent types not declared in vertical.json: "
            f"{sorted(unknown)} — they will use generic fallback rendering."
        )
    return agents


def _emit(event_queue: queue.Queue | None, event_type: str, data: dict) -> None:
    """Push an SSE event into the queue if one is provided."""
    if event_queue is not None:
        event_queue.put({"type": event_type, "data": data, "ts": time.time()})


def _quick_json_ok(raw: str) -> bool:
    """Cheap pre-check: does the LLM response contain a parseable JSON object?
    Used to decide whether to retry once at temperature=0 before giving up."""
    if not raw:
        return False
    try:
        match = re.search(r'\{[\s\S]*\}', raw)
        if not match:
            return False
        json.loads(match.group(0))
        return True
    except Exception:
        return False


def _belief_validation_enabled() -> bool:
    return os.getenv("CASCADE_BELIEF_VALIDATE", "0") == "1"


def _negotiation_enabled() -> bool:
    return os.getenv("CASCADE_FACTION_NEGOTIATION", "0") == "1"


def _faction_key(agent: Agent) -> str | None:
    """Grouping key for intra-tier peer visibility, from the manifest's
    per-type faction_key attribute. None = no faction grouping."""
    ctx = agent.vertical
    attr = ctx.type_config(agent.type).faction_key if ctx else None
    if not attr:
        return None
    return f"{attr}:{agent.attributes.get(attr, '')}"


def _build_peer_block(agent: Agent, tier_reactions_so_far: list[dict]) -> str:
    """Build the intra-faction peer context string for an agent's prompt."""
    key = _faction_key(agent)
    if not key:
        return ""

    peers = [
        r for r in tier_reactions_so_far
        if r.get("_faction_key") == key and r.get("agent_id") != agent.id
    ]
    if not peers:
        return ""

    # Last 3 by order + top 2 by intensity, deduplicated, capped at 5
    last_3 = peers[-3:]
    top_2 = sorted(peers, key=lambda r: r.get("intensity", 0.0), reverse=True)[:2]
    seen: set[str] = set()
    selected: list[dict] = []
    for r in last_3 + top_2:
        aid = r.get("agent_id", "")
        if aid not in seen:
            seen.add(aid)
            selected.append(r)
        if len(selected) == 5:
            break

    lines = []
    for r in selected:
        fault = f", fault line: {r['fault_line']}" if r.get("fault_line") else ""
        stmt = r.get("public_statement", "")
        lines.append(
            f"  - {r['agent_name']}: {r.get('action', 'silent')} "
            f"(sentiment {r.get('post_sentiment', 0.0):+.2f}, "
            f"intensity {r.get('intensity', 0.0):.2f}{fault})"
            + (f' — "{stmt}"' if stmt else "")
        )
    return "\n".join(lines)


def _default_max_workers() -> int:
    """Provider-aware default worker count.

    API providers handle server-side concurrency well — default to 8 parallel
    threads. Ollama is local and serialises requests unless OLLAMA_NUM_PARALLEL
    is explicitly raised. CASCADE_MAX_WORKERS always overrides.
    """
    explicit = os.getenv("CASCADE_MAX_WORKERS", "").strip()
    if explicit:
        return max(1, int(explicit))
    provider = os.getenv("CASCADE_LLM_PROVIDER", "ollama").lower()
    if provider == "ollama":
        return max(1, int(os.getenv("OLLAMA_NUM_PARALLEL", "1")))
    return 8  # hosted APIs / mock


def _chunk(seq: list, n: int):
    """Yield successive n-sized chunks from seq."""
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def _agent_search_enabled(agent: Agent) -> bool:
    """Per-agent web search: manifest-declared types only (they benefit from
    "what has THIS entity said recently?" grounding), unless
    CASCADE_PER_AGENT_SEARCH_ALL=1 re-enables it for everyone."""
    if os.getenv("CASCADE_PER_AGENT_SEARCH_ALL", "0") == "1":
        return True
    ctx = agent.vertical
    return bool(ctx and ctx.type_config(agent.type).search_enabled)


def _evaluate_tier_parallel(
    tier: float,
    tier_agents: list,
    stimulus: dict,
    context: dict,
    agent_map: dict,
    event_queue: "queue.Queue | None",
    use_web: bool,
    executor: ThreadPoolExecutor,
    max_workers: int,
    stop_flag: "Event | None",
    pause_flag: "Event | None",
) -> list[dict]:
    """Evaluate all agents in a tier using batched parallelism.

    Agents are processed in chunks of `max_workers`. Chunks run sequentially so
    each chunk can see the completed reactions of prior chunks (preserving
    intra-tier peer visibility for same-faction agents). Within each chunk,
    agents run in parallel.

    Each worker receives a shallow copy of stimulus with its own per-agent
    injections so shared-dict mutations don't race. ContextVars (cost_tracker,
    annotate) are propagated into worker threads via copy_context().
    """
    tier_reactions: list[dict] = []

    for chunk in _chunk(tier_agents, max_workers):
        # Honour pause/stop between chunks (in-flight chunk always finishes).
        while pause_flag and pause_flag.is_set():
            if stop_flag and stop_flag.is_set():
                return tier_reactions
            time.sleep(0.25)
        if stop_flag and stop_flag.is_set():
            return tier_reactions

        _emit(event_queue, "chunk_start", {
            "tier": tier,
            "agents": [
                {"agent_id": a.id, "agent_name": a.name, "agent_type": a.type}
                for a in chunk
            ],
            "concurrent": len(chunk),
            "message": f"Evaluating {len(chunk)} agents concurrently...",
        })

        # Build per-agent stimulus copies BEFORE dispatching (peer block is based
        # on reactions committed so far — all prior chunks — which is thread-safe
        # to read since they are already finalised).
        tasks: list[tuple] = []
        for agent in chunk:
            s = dict(stimulus)  # shallow copy; nested values are read-only during eval
            pb = _build_peer_block(agent, context["tier_reactions"][tier])
            if pb:
                s["_peer_context"] = pb
            tasks.append((agent, s))

        # Dispatch chunk in parallel. copy_context() propagates ContextVars
        # (cost_tracker phase/agent annotations + the shared usage-log reference)
        # into each worker thread. list.append is GIL-atomic so usage-log writes
        # from multiple threads are safe without an explicit lock.
        futures = []
        for agent, s in tasks:
            cctx = contextvars.copy_context()
            futures.append(
                executor.submit(
                    cctx.run, _evaluate_agent,
                    agent, s, context, agent_map, event_queue, use_web,
                )
            )

        # Commit results in submission order for deterministic report ordering.
        for (agent, _s), fut in zip(tasks, futures):
            try:
                reaction = fut.result()
            except Exception:
                continue  # _evaluate_agent already returns a safe fallback on errors
            tier_reactions.append(reaction)
            context["tier_reactions"][tier].append(reaction)

    return tier_reactions


def _evaluate_member_rollup(
    agent: Agent,
    stimulus: dict,
    context: dict,
    event_queue: queue.Queue | None,
) -> dict | None:
    """Deterministic non-LLM path for aggregate types: synthesise this agent's
    reaction from its already-evaluated member agents (manifest `aggregation`
    config: member_type + membership_attr naming the parent).

    Returns None when no member reactions are available yet — the caller falls
    back to a normal LLM evaluation.
    """
    ctx = agent.vertical
    agg = ctx.type_config(agent.type).aggregation if ctx else None
    if agg is None:
        return None

    members = [
        r
        for reactions in context.get("tier_reactions", {}).values()
        for r in reactions
        if r.get("agent_type") == agg.member_type
        and str(r.get(agg.membership_attr, "")) in (agent.name, agent.id)
    ]
    if not members:
        return None

    _emit(event_queue, "agent_start", {
        "agent_id": agent.id,
        "agent_name": agent.name,
        "agent_type": agent.type,
        "tier": agent.tier,
        "pre_sentiment": agent.current_sentiment,
    })
    _emit(event_queue, "agent_thinking", {
        "agent_id": agent.id,
        "message": f"{agent.name} aggregating {len(members)} member reactions (no LLM call)...",
        "web_context_available": False,
    })

    n = len(members)
    delta = sum(float(m.get("sentiment_delta", 0.0)) for m in members) / n
    intensity = sum(float(m.get("intensity", 0.0)) for m in members) / n
    actions = Counter(m.get("action", "silent") for m in members)
    action = actions.most_common(1)[0][0]
    fault_counts = Counter(m["fault_line"] for m in members if m.get("fault_line"))
    top_fault = fault_counts.most_common(1)
    fault_line = top_fault[0][0] if top_fault and top_fault[0][1] >= 2 else None

    pre = agent.current_sentiment
    agent.current_sentiment = _soft_saturate(pre + delta)

    reaction = {
        "agent_id": agent.id,
        "agent_name": agent.name,
        "agent_type": agent.type,
        "tier": agent.tier,
        "action": action,
        "sentiment_delta": round(delta, 4),
        "intensity": round(intensity, 4),
        "pre_sentiment": pre,
        "post_sentiment": agent.current_sentiment,
        "fault_line": fault_line,
        "internal_conflict": None,
        "reason": (
            f"Aggregated from {n} {agg.member_type} reactions: dominant action "
            f"'{action}', mean sentiment shift {delta:+.3f}."
        ),
        "public_statement": "",
        "thought_chain": [
            f"{n} member reactions rolled up ({', '.join(f'{a}×{c}' for a, c in actions.most_common(3))})."
        ],
        "aggregated_from": [m.get("agent_id", "") for m in members],
        "constraint_applied": None,
        "rebel_tendency": agent.rebel_tendency,
        "web_context_used": False,
        "web_context": "",
        "confidence": 0.6,
        # Deterministic aggregate (no LLM) — not subject to hallucination; the
        # consistency field is kept present so every reaction has a uniform schema.
        "consistency": {
            "sentiment_z": 0.0, "intensity_z": 0.0, "basis": "aggregate",
            "is_outlier": False, "consistency": 1.0,
        },
        "eval_ms": 0,
    }

    try:
        save_reaction(agent.id, reaction, stimulus.get("text", ""), sim_id=stimulus.get("id"))
    except Exception:
        pass

    _emit(event_queue, "agent_result", {**reaction})
    return reaction


def _evaluate_agent(
    agent: Agent,
    stimulus: dict,
    context: dict,
    agent_map: dict[str, Agent],
    event_queue: queue.Queue | None = None,
    use_web_search: bool = True,
    save_memory: bool = True,
) -> dict:
    t0 = time.time()
    ctx = agent.vertical

    # Aggregate types roll up member reactions when available (no LLM call).
    rollup = _evaluate_member_rollup(agent, stimulus, context, event_queue)
    if rollup is not None:
        return rollup

    _emit(event_queue, "agent_start", {
        "agent_id": agent.id,
        "agent_name": agent.name,
        "agent_type": agent.type,
        "tier": agent.tier,
        "pre_sentiment": agent.current_sentiment,
    })

    # Web search grounding (tools module is optional plumbing — degrade quietly).
    web_context = ""
    web_sources: list[dict] = []
    if use_web_search and _agent_search_enabled(agent):
        try:
            from ..llm.tools import search_agent_context_with_sources
            _emit(event_queue, "agent_searching", {
                "agent_id": agent.id,
                "agent_name": agent.name,
                "message": f"{agent.name} searching for real-world context...",
            })
            web_context, web_sources = search_agent_context_with_sources(
                ctx, agent.name, agent.type, stimulus.get("text", "")
            )
        except Exception:
            web_context = ""
            web_sources = []

    _emit(event_queue, "agent_thinking", {
        "agent_id": agent.id,
        "message": f"{agent.name} evaluating stimulus through {agent.type} lens...",
        "web_context_available": bool(web_context),
    })

    prompt = agent.build_evaluation_prompt(stimulus, web_context=web_context)
    eval_temp = ctx.type_config(agent.type).temperature if ctx else None
    system_prompt = ctx.render_block("system_prompt") if ctx else ""

    # ── DEBUG: print prompt to server stdout (set CASCADE_DEBUG_PROMPTS=1) ──
    if os.getenv("CASCADE_DEBUG_PROMPTS", "0") == "1":
        try:
            _sep = "=" * 80
            _safe = prompt.encode("ascii", "replace").decode("ascii")
            print(f"\n{_sep}", flush=False)
            print(f"[PROMPT] agent={agent.id}  type={agent.type}  tier={agent.tier}  name={agent.name}", flush=False)
            print(_sep, flush=False)
            print(_safe, flush=True)
            print(f"{_sep}\n", flush=True)
        except Exception:
            pass

    # Per-tier provider/model override — CASCADE_TIER_PROVIDERS /
    # CASCADE_TIER_MODELS. Format: "1:anthropic,3:ollama" or
    # "3:claude-haiku-4-5,2.5:claude-sonnet-4-6" respectively.
    def _tier_override(env_var: str) -> str | None:
        raw = os.getenv(env_var, "").strip()
        if not raw:
            return None
        for entry in raw.split(","):
            entry = entry.strip()
            if ":" not in entry:
                continue
            t_str, v_str = entry.split(":", 1)
            try:
                if float(t_str.strip()) == agent.tier:
                    return v_str.strip()
            except ValueError:
                pass
        return None

    _tier_provider = _tier_override("CASCADE_TIER_PROVIDERS")
    if _tier_provider:
        _tier_provider = _tier_provider.lower()
    _tier_model = _tier_override("CASCADE_TIER_MODELS")

    try:
        with cost_tracker.annotate(phase="evaluate", agent_id=agent.id):
            llm_response = get_llm_response(
                prompt,
                system=system_prompt,
                temperature=eval_temp,
                provider=_tier_provider,
                model=_tier_model,
            )
        # If first attempt didn't produce parseable JSON, retry once at temp=0.
        if not _quick_json_ok(llm_response):
            try:
                with cost_tracker.annotate(phase="evaluate_retry", agent_id=agent.id):
                    retry = get_llm_response(prompt, system=system_prompt, temperature=0.0)
                if _quick_json_ok(retry):
                    llm_response = retry
            except Exception:
                pass  # fall through to whatever first attempt returned
    except Exception:
        llm_response = json.dumps({
            "sentiment_delta": 0.0,
            "intensity": 0.0,
            "action": "silent",
            "reason": "",
            "fault_line": None,
            "internal_conflict": None,
            "public_statement": "",
            "thought_chain": [],
            "_parse_failed": True,
        })

    reaction = agent.evaluate(stimulus, llm_response, web_context=web_context)

    # --- Belief alignment validation (manifest-flagged types only) ---
    reaction["belief_alignment"] = {"aligned": True, "explanation": "not_checked", "regenerated": False}
    _validate = bool(ctx and ctx.type_config(agent.type).belief_validate)
    if _validate and _belief_validation_enabled():
        try:
            from ..agents.belief_validator import validate_belief_alignment
            with cost_tracker.annotate(phase="belief_check", agent_id=agent.id):
                aligned, explanation, hint = validate_belief_alignment(
                    agent, stimulus, reaction, web_context
                )
            reaction["belief_alignment"] = {
                "aligned": aligned,
                "explanation": explanation,
                "regenerated": False,
            }
            _emit(event_queue, "belief_check", {
                "agent_id": agent.id,
                "agent_name": agent.name,
                "aligned": aligned,
                "explanation": explanation,
                "regenerated": False,
            })
            if (not aligned) and hint:
                # Regenerate once with the corrective hint injected via stimulus.
                stimulus_aug = dict(stimulus)
                stimulus_aug["_belief_hint"] = hint
                prompt2 = agent.build_evaluation_prompt(stimulus_aug, web_context=web_context)
                try:
                    with cost_tracker.annotate(phase="belief_regen", agent_id=agent.id):
                        llm2 = get_llm_response(prompt2, system=system_prompt, temperature=eval_temp)
                except Exception:
                    llm2 = json.dumps({
                        "sentiment_delta": 0.0, "intensity": 0.0, "action": "silent",
                        "reason": "", "fault_line": None, "internal_conflict": None,
                        "public_statement": "", "thought_chain": [], "_parse_failed": True,
                    })
                # Re-evaluate. agent.current_sentiment was already advanced by the
                # first evaluate() call; undo it so the regen replaces, not stacks.
                first_delta = float(reaction.get("sentiment_delta", 0.0))
                agent.current_sentiment = max(-1.0, min(1.0, agent.current_sentiment - first_delta))
                reaction = agent.evaluate(stimulus, llm2, web_context=web_context)
                reaction["belief_alignment"] = {
                    "aligned": True,
                    "explanation": f"Regenerated after misalignment: {explanation}",
                    "regenerated": True,
                }
                _emit(event_queue, "belief_check", {
                    "agent_id": agent.id,
                    "agent_name": agent.name,
                    "aligned": True,
                    "explanation": f"Regenerated: {explanation}",
                    "regenerated": True,
                })
        except ImportError:
            pass  # validator module not present in this build
        except Exception as exc:
            reaction["belief_alignment"] = {
                "aligned": True,
                "explanation": f"validator_error: {str(exc)[:100]}",
                "regenerated": False,
            }

    reaction["eval_ms"] = int((time.time() - t0) * 1000)
    reaction["web_context"] = web_context
    reaction["sources"] = web_sources
    reaction["_faction_key"] = _faction_key(agent)

    # Self-consistency check (label-free): is this reaction's sentiment/intensity
    # a statistical outlier vs the agent's own history AND its same-type cohort
    # this run? Never raises; neutral score on any failure.
    try:
        _parent = stimulus.get("_parent_sim_id")
        _chain_ids = [_parent] if _parent and os.getenv("CASCADE_MEMORY", "global").lower() == "chain" else None
        own_history = load_memory(agent.id, sim_ids=_chain_ids)
        cohort = [
            r for r in context.get("tier_reactions", {}).get(agent.tier, [])
            if r.get("agent_type") == agent.type and r.get("agent_id") != agent.id
        ]
        flags = flag_reaction(reaction, own_history, cohort)
        reaction["consistency"] = flags
        if flags.get("is_outlier"):
            reaction["confidence"] = round(reaction.get("confidence", 0.5) * 0.6, 3)
    except Exception:
        reaction["consistency"] = {
            "sentiment_z": 0.0, "intensity_z": 0.0, "basis": "none",
            "is_outlier": False, "consistency": 1.0,
        }

    # Persist reaction to agent memory for future simulations.
    # save_memory=False in negotiation rounds — the caller saves only the final r2.
    if save_memory:
        try:
            save_reaction(agent.id, reaction, stimulus.get("text", ""), sim_id=stimulus.get("id"))
        except Exception:
            pass

    _emit(event_queue, "agent_result", {
        "agent_id": agent.id,
        "agent_name": agent.name,
        "agent_type": agent.type,
        "tier": agent.tier,
        "action": reaction.get("action", "silent"),
        "sentiment_delta": reaction.get("sentiment_delta", 0.0),
        "pre_sentiment": reaction.get("pre_sentiment", 0.0),
        "post_sentiment": reaction.get("post_sentiment", 0.0),
        "intensity": reaction.get("intensity", 0.0),
        "fault_line": reaction.get("fault_line"),
        "reason": reaction.get("reason", ""),
        "public_statement": reaction.get("public_statement", ""),
        "thought_chain": reaction.get("thought_chain", []),
        "internal_conflict": reaction.get("internal_conflict"),
        "constraint_applied": reaction.get("constraint_applied"),
        "belief_alignment": reaction.get("belief_alignment"),
        "web_context_used": reaction.get("web_context_used", False),
        "web_context": reaction.get("web_context", ""),
        "sources": reaction.get("sources", []),
        "confidence": reaction.get("confidence"),
        "consistency": reaction.get("consistency"),
        "eval_ms": reaction["eval_ms"],
    })

    return reaction


def run_simulation(
    stimulus: dict,
    ctx: VerticalContext | None = None,
    seed_file: str | None = None,
    event_queue: queue.Queue | None = None,
    stop_flag: Event | None = None,
    pause_flag: Event | None = None,
) -> dict:
    """Run a full tier-cascade simulation for the given stimulus.

    ``ctx`` selects the vertical; None resolves via CASCADE_VERTICAL_DIR.
    If event_queue is provided, SSE events are pushed for live streaming.
    """
    ctx = ctx or get_vertical()

    def _on_llm_record(entry: dict, running: dict) -> None:
        # Stream per-call usage + rolling totals into the SSE feed so the
        # live preview can update the cost/token panel without polling.
        _emit(event_queue, "llm_usage", {"call": entry, "running": running})

    with cost_tracker.track_usage(on_record=_on_llm_record) as usage_log:
        return _run_simulation_inner(
            stimulus, ctx, seed_file, event_queue, stop_flag, usage_log, pause_flag
        )


def _build_report_safe(simulation_id, stimulus, reactions, propagation, agent_map, ctx):
    """Build the full report; fall back to a raw results dict until the
    reporting layer is available."""
    try:
        from ..reporting.report import build_report
    except ImportError:
        return {
            "simulation_id": simulation_id,
            "stimulus": {k: v for k, v in stimulus.items() if not k.startswith("_")},
            "reactions": reactions,
            "propagation": propagation,
            "fault_lines": sorted(
                {r["fault_line"] for r in reactions if r.get("fault_line")}
            ),
        }
    with cost_tracker.annotate(phase="report", agent_id=None):
        return build_report(
            simulation_id, stimulus, reactions, propagation,
            agent_map=agent_map, ctx=ctx,
        )


def _run_simulation_inner(
    stimulus: dict,
    ctx: VerticalContext,
    seed_file: str | None,
    event_queue: queue.Queue | None,
    stop_flag: Event | None,
    usage_log: list[dict],
    pause_flag: Event | None = None,
) -> dict:
    simulation_id = stimulus.get("id") or f"SIM-{uuid.uuid4().hex[:8].upper()}"
    stimulus["id"] = simulation_id

    _emit(event_queue, "sim_start", {
        "simulation_id": simulation_id,
        "stimulus": stimulus,
        "message": "Simulation initialising — loading agents...",
    })

    agents = load_agents(ctx, seed_file)

    # Attach the voice corpus once so agents can inject verbatim quotes.
    stimulus["_voice_corpus"] = ctx.load_voice_corpus()

    # Canonical issuer id, resolved once for every agent's constraint checks.
    if not stimulus.get("_issuing_entity_id"):
        resolved = ctx.issuers.resolve(stimulus.get("issuing_entity", ""))
        if resolved:
            stimulus["_issuing_entity_id"] = resolved

    agent_map: dict[str, Agent] = {a.id: a for a in agents}

    # REPRO mode: force deterministic settings regardless of caller values.
    _repro = os.getenv("CASCADE_REPRO") == "1"

    # Fetch a shared event background briefing once per simulation.
    use_web = (not _repro) and os.getenv("CASCADE_WEB_SEARCH", "1") != "0" and not stimulus.get("_no_web")
    if use_web:
        _emit(event_queue, "context_fetch", {
            "message": "Researching event background — expanding queries and searching...",
        })
        try:
            from ..llm.tools import fetch_event_context
            event_ctx = fetch_event_context(ctx, stimulus)
            stimulus["_event_web_context"] = event_ctx.get("briefing", "")
            stimulus["_event_web_sources"] = event_ctx.get("sources", [])
            _emit(event_queue, "context_ready", {
                "message": f"Event briefing ready — {len(event_ctx.get('raw_headlines', []))} sources, "
                           f"{len(event_ctx.get('queries', []))} queries.",
                "briefing": event_ctx.get("briefing", ""),
                "queries": event_ctx.get("queries", []),
                "sources": event_ctx.get("sources", [])[:5],
            })
        except Exception:
            stimulus["_event_web_context"] = ""
            stimulus["_event_web_sources"] = []

    all_tier_ids = sorted(ctx.tier_names)
    depth = str(stimulus.get("depth", "")).upper()
    exclude_types = set(stimulus.get("exclude_types", []))

    if depth == "CUSTOM" and stimulus.get("custom_tiers"):
        tier_limit = sorted(
            t for t in {float(x) for x in stimulus["custom_tiers"]} if t in ctx.tier_names
        )
    else:
        tier_limit = [
            float(t) for t in ctx.manifest.depth_tiers.get(depth, all_tier_ids)
        ]

    all_reactions: list[dict] = []
    all_propagation: list[dict] = []
    all_negotiation: list[dict] = []

    # Cross-tier context: lets aggregate types read already-evaluated member
    # reactions from earlier tiers.
    context: dict = {
        "tier_reactions": {t: [] for t in all_tier_ids},
    }

    max_workers = 1 if _repro else _default_max_workers()
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        for tier in tier_limit:
            tier_agents = [a for a in agents if a.tier == tier]

            # Respect simulation_active flag on seed agents — False means skip
            # this agent for this run without deleting it from the seed.
            tier_agents = [a for a in tier_agents if getattr(a, "simulation_active", True) is not False]

            # Stimulus-level type exclusion (e.g. run without observer/media agents).
            if exclude_types:
                tier_agents = [a for a in tier_agents if a.type not in exclude_types]

            # Agents already represented by another agent this run (e.g. a person
            # who also appears as a role-holder at an earlier tier) — seed marks
            # them with attributes.represented_elsewhere to avoid double-counting.
            skipped = [a.id for a in tier_agents if a.attributes.get("represented_elsewhere")]
            if skipped:
                tier_agents = [a for a in tier_agents if not a.attributes.get("represented_elsewhere")]
                _emit(event_queue, "info", {
                    "message": f"Skipping {len(skipped)} agent(s) already represented at an earlier tier: "
                               + ", ".join(skipped),
                })

            tier_name = ctx.tier_display(tier)

            _emit(event_queue, "tier_start", {
                "tier": tier,
                "tier_name": tier_name,
                "agent_count": len(tier_agents),
                "message": f"Entering {tier_name} — evaluating {len(tier_agents)} agents...",
            })

            tier_reactions = _evaluate_tier_parallel(
                tier, tier_agents, stimulus, context, agent_map,
                event_queue, use_web, executor, max_workers, stop_flag, pause_flag,
            )

            # Early-stop: include this tier's partial reactions then return.
            if stop_flag and stop_flag.is_set():
                all_reactions.extend(tier_reactions)
                _emit(event_queue, "error", {"message": "Simulation stopped by user."})
                if event_queue is not None:
                    event_queue.put(None)
                partial = _build_report_safe(
                    simulation_id, stimulus, all_reactions, all_propagation, agent_map, ctx
                )
                partial["llm_usage"] = _attach_usage_summary(usage_log)
                return partial

            # Faction negotiation round (env-gated; tiers whose agents negotiate;
            # always off under repro).
            negotiators = [
                a for a in tier_agents if ctx.type_config(a.type).negotiates
            ]
            if negotiators and _negotiation_enabled() and not _repro:
                from .negotiation import run_negotiation_round
                _emit(event_queue, "tier_start", {
                    "tier": tier,
                    "tier_name": f"{tier_name} — NEGOTIATION ROUND",
                    "agent_count": len(negotiators),
                    "message": "Running negotiation round — factions revising after seeing rivals...",
                })
                tier_reactions, neg_log = run_negotiation_round(
                    negotiators, tier_reactions, stimulus, context, agent_map,
                    evaluate_fn=_evaluate_agent, event_queue=event_queue,
                )
                context["tier_reactions"][tier] = tier_reactions
                all_negotiation.extend(neg_log)

            # Build a context summary of this tier's decisions for later tiers to see
            tier_summary_lines = [
                f"  - {r['agent_name']} ({r['agent_type']}): chose to {r.get('action', 'silent')} "
                f"(sentiment {r.get('post_sentiment', 0.0):+.2f}"
                + (f", fault line: {r['fault_line']}" if r.get("fault_line") else "")
                + ")"
                for r in tier_reactions
            ]
            stimulus[f"_tier{tier:g}_context"] = "\n".join(tier_summary_lines)

            hop_cap = stimulus.get("propagation_hops") or int(
                os.getenv("CASCADE_PROP_HOPS", "1")
            )
            prop_log = propagate(
                tier_reactions, agent_map, hop_cap=hop_cap,
                dampened_pairs=ctx.dampened_pairs(),
            )
            all_reactions.extend(tier_reactions)
            all_propagation.extend(prop_log)

            for edge in prop_log:
                _emit(event_queue, "propagation", {
                    "from_agent": edge.get("from"),
                    "to_agent": edge.get("to"),
                    "hop": edge.get("hop", 0),
                    "delta_transferred": round(edge.get("delta_transferred", 0), 3),
                    "message": f"Influence: {edge.get('from')} → {edge.get('to')} hop={edge.get('hop', 0)} (Δ {edge.get('delta_transferred', 0):+.3f})",
                })

            _emit(event_queue, "tier_complete", {
                "tier": tier,
                "tier_name": tier_name,
                "reactions_count": len(tier_reactions),
                "propagation_edges": len(prop_log),
            })

        report = _build_report_safe(
            simulation_id, stimulus, all_reactions, all_propagation, agent_map, ctx
        )

        report["negotiation"] = all_negotiation  # empty list when negotiation is off
        report["llm_usage"] = _attach_usage_summary(usage_log)
        stimulus.pop("_voice_corpus", None)

        _emit(event_queue, "sim_complete", {
            "simulation_id": simulation_id,
            "fault_lines_count": len(report.get("fault_lines", [])),
            "llm_usage": report["llm_usage"]["summary"],
            "message": "Simulation complete.",
        })

        if event_queue is not None:
            event_queue.put(None)

        return report
    finally:
        executor.shutdown(wait=True)


def _attach_usage_summary(usage_log: list[dict]) -> dict:
    """Build the {summary, calls} block stamped onto the final report."""
    return {
        "summary": cost_tracker.summarise(usage_log),
        "calls": list(usage_log),
    }
