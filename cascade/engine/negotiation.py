"""Faction negotiation round.

One bounded revision pass: each negotiating agent sees its rivals' round-1
stances and may revise. Which agent types negotiate is declared per type in
the vertical manifest (``negotiates: true``); the round itself is gated by
CASCADE_FACTION_NEGOTIATION=1.
"""

from __future__ import annotations

import contextvars
import queue
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

from ..agents.base import Agent
from ..core.memory import save_reaction
from ..llm import cost_tracker


def run_negotiation_round(
    tier_agents: list[Agent],
    round1_reactions: list[dict],
    stimulus: dict,
    context: dict,
    agent_map: dict[str, Agent],
    evaluate_fn: Callable,
    event_queue: queue.Queue | None = None,
) -> tuple[list[dict], list[dict]]:
    """Returns (revised_reactions, negotiation_log). The negotiation_log records
    per-agent revision deltas and is included in the report's "negotiation" block.

    Each agent gets its own stimulus copy (no shared _rival_context mutation),
    enabling safe parallel evaluation. save_memory=False suppresses the double
    write — this function saves only the final r2 reaction.
    """
    r1_by_id = {r["agent_id"]: r for r in round1_reactions}

    # Build per-agent tasks upfront (rival context is a snapshot of r1, safe to
    # compute before any r2 evaluation starts).
    tasks: list[tuple[Agent, dict, dict]] = []  # (agent, agent_stimulus, r1)
    for agent in tier_agents:
        r1 = r1_by_id.get(agent.id)
        if r1 is None:
            continue
        rival_lines = []
        for other_r in round1_reactions:
            if other_r["agent_id"] == agent.id:
                continue
            fault = f", fault line: {other_r['fault_line']}" if other_r.get("fault_line") else ""
            stmt = other_r.get("public_statement", "")
            rival_lines.append(
                f"  - {other_r['agent_name']}: {other_r.get('action', 'silent')} "
                f"(sentiment {other_r.get('post_sentiment', 0.0):+.2f}{fault})"
                + (f' — "{stmt}"' if stmt else "")
            )
        agent_stim = {**stimulus, "_rival_context": "\n".join(rival_lines)} if rival_lines else dict(stimulus)
        tasks.append((agent, agent_stim, r1))

    def _negotiate_one(agent: Agent, agent_stim: dict, r1: dict) -> dict:
        if not agent_stim.get("_rival_context"):
            return r1
        try:
            # Undo round-1's sentiment advance so the revision replaces, not stacks.
            first_delta = float(r1.get("sentiment_delta", 0.0))
            agent.current_sentiment = max(-1.0, min(1.0, agent.current_sentiment - first_delta))
            with cost_tracker.annotate(phase="negotiation", agent_id=agent.id):
                r2 = evaluate_fn(
                    agent, agent_stim, context, agent_map,
                    event_queue=event_queue, use_web_search=False,
                    save_memory=False,  # suppress double write — saved below
                )
            if event_queue is not None:
                event_queue.put({
                    "type": "negotiation_round",
                    "data": {
                        "agent_id": agent.id,
                        "agent_name": agent.name,
                        "round1_action": r1.get("action", "silent"),
                        "round2_action": r2.get("action", "silent"),
                        "changed": r1.get("action") != r2.get("action"),
                    },
                    "ts": 0,
                })
            return r2
        except Exception:
            return r1

    revised: list[dict] = []
    negotiation_log: list[dict] = []

    with ThreadPoolExecutor(max_workers=min(len(tasks), 4) or 1) as ex:
        futures = []
        for agent, agent_stim, r1 in tasks:
            cctx = contextvars.copy_context()
            futures.append((agent, r1, ex.submit(cctx.run, _negotiate_one, agent, agent_stim, r1)))

        for agent, r1, fut in futures:
            try:
                r2 = fut.result()
            except Exception:
                r2 = r1
            revised.append(r2)
            # Save only the final (r2) reaction — r1 was already saved by the
            # normal tier evaluation path; overwrite so memory reflects the
            # revised stance.
            try:
                save_reaction(agent.id, r2, stimulus.get("text", ""), sim_id=stimulus.get("id"))
            except Exception:
                pass
            negotiation_log.append({
                "agent_id": agent.id,
                "agent_name": r2.get("agent_name", agent.name),
                "round1_action": r1.get("action", "silent"),
                "round2_action": r2.get("action", "silent"),
                "round1_sentiment": round(float(r1.get("post_sentiment", 0.0)), 3),
                "round2_sentiment": round(float(r2.get("post_sentiment", 0.0)), 3),
                "changed": r1.get("action") != r2.get("action"),
            })

    return revised, negotiation_log
