"""Influence graph propagation.

After each tier is evaluated, propagate sentiment deltas along influence_edges
weighted by influence_weight of the source agent.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..agents.base import Agent


# Default hop cap — override per-stimulus via stimulus["propagation_hops"]
# or globally via CASCADE_PROP_HOPS env var.
_DEFAULT_HOP_CAP = int(os.getenv("CASCADE_PROP_HOPS", "1"))


def _soft_saturate(x: float) -> float:
    """Soft saturation toward ±1.0 via tanh.

    Replaces a hard clip `max(-1.0, min(1.0, x))`, which caused multiple
    incoming negative edges to pin many peer segments at exactly -1.00 —
    destroying heatmap resolution. tanh asymptotes without ever reaching the
    floor/ceiling, so a node hit by 5 hostile edges ends up at -0.96, not
    -1.00 like its 30 neighbours.
    """
    return math.tanh(x)


def propagate(
    reactions: list[dict],
    agent_map: dict[str, "Agent"],
    propagation_factor: float = 0.4,
    hop_cap: int | None = None,
    hop_decay: float = 0.5,
    dampened_pairs: dict[tuple[str, str], float] | None = None,
) -> list[dict]:
    """For each reaction, push a fraction of its sentiment_delta to the agent's
    influence_edges. Returns a list of secondary propagation events logged.

    Args:
      hop_cap: max propagation passes. None → use CASCADE_PROP_HOPS env var
        (default 1). Higher values re-run using newly-modified sentiments.
      hop_decay: per-hop multiplier applied to transfer strength (0.5 → each
        additional hop carries half the signal of the previous hop). Prevents
        distant nodes from receiving the same weight as direct neighbours.
      dampened_pairs: optional {(source_type, target_type): factor} map from
        the vertical manifest. Edges between the given agent types are scaled
        by the factor — e.g. geographic neighbours that share sentiment with
        weaker coupling than direct organizational edges.

    Path tracking: each event carries the set of agent_ids already visited on
    its propagation chain. Targets already in the path are skipped, preventing
    bounce-back on symmetric peer edges.
    """
    if hop_cap is None:
        hop_cap = _DEFAULT_HOP_CAP
    dampened_pairs = dampened_pairs or {}

    propagation_log = []

    # Seed initial events with an empty path (origin not yet visited).
    # _path is the frozenset of agent_ids already on this chain — we skip
    # any target that is already in it.
    current_events: list[dict] = [
        {**r, "_path": frozenset(), "_hop": 0}
        for r in reactions
    ]

    for hop_idx in range(max(1, hop_cap)):
        decay = hop_decay ** hop_idx  # hop 0 → 1.0, hop 1 → 0.5, hop 2 → 0.25 …
        new_events: list[dict] = []

        for event in current_events:
            agent_id = event.get("agent_id")
            if not agent_id or agent_id not in agent_map:
                continue

            path: frozenset[str] = event.get("_path", frozenset())
            source = agent_map[agent_id]
            delta = float(event.get("sentiment_delta", 0.0))
            if abs(delta) < 0.01:
                continue

            for target_id in source.influence_edges:
                if target_id not in agent_map:
                    continue
                if target_id in path:
                    continue  # bounce-back prevention
                target = agent_map[target_id]

                # Relationship weight: positive = ally (amplify), negative = rival (dampen/invert)
                # Stored in source.attributes["relationships"] as {agent_id: float -1..1}
                rel = float(source.attributes.get("relationships", {}).get(target_id, 0.0))
                base = source.influence_weight * propagation_factor * decay
                if rel > 0:
                    transfer_factor = base * (1.0 + rel * 0.5)   # allies amplify up to 1.5×
                elif rel < 0:
                    transfer_factor = base * (1.0 + rel * 0.8)   # rivals dampen; at -1.0 → near 0 or invert
                else:
                    transfer_factor = base

                # Vertical-declared dampened type pairs (e.g. geographic
                # neighbour↔neighbour edges couple more weakly).
                pair_factor = dampened_pairs.get((source.type, target.type))
                if pair_factor is not None:
                    transfer_factor *= pair_factor

                transferred = round(delta * transfer_factor, 4)
                before = target.current_sentiment
                target.current_sentiment = _soft_saturate(target.current_sentiment + transferred)
                event_record = {
                    "from": agent_id,
                    "to": target_id,
                    "hop": hop_idx,
                    "delta_transferred": transferred,
                    "relationship": round(rel, 3),
                    "target_sentiment_before": round(before, 4),
                    "target_sentiment_after": round(target.current_sentiment, 4),
                }
                propagation_log.append(event_record)
                new_events.append({
                    "agent_id": target_id,
                    "sentiment_delta": transferred,
                    "_path": path | {agent_id},
                    "_hop": hop_idx + 1,
                })

        if not new_events:
            break
        current_events = new_events

    return propagation_log
