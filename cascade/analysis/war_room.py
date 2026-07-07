"""War Room — multi-turn adversarial campaign primitives.

The opponent move *tree* (``opponent_tree.build_opponent_tree``) projects each
rival's candidate counter-moves. The War Room picks, for each rival, the single
move they are most likely to actually make and that does the most damage — so
the campaign can promote it to a real counter-cascade automatically.

``score_move`` / ``pick_best_move`` / ``best_counters`` are pure over the tree
dicts (no LLM, no engine, no store) and are the testable heart of the turn loop.
Persistence is inverted: pass ``persist(sim_id, stimulus, result, status)``.
"""

from __future__ import annotations

import uuid
from typing import Callable

# Likelihood label → probability weight. Rivals act on what they're likely to do.
_LIKELIHOOD_WEIGHT = {"HIGH": 1.0, "MEDIUM": 0.6, "LOW": 0.3}


def score_move(move: dict) -> float:
    """Rank one counter-move by ``likelihood × projected coalition damage``.

    Damage is proxied by the number of named blocs that flip/waver
    (``likely_flips``), with a premium for opening a brand-new cleavage rather
    than re-exploiting a known one.
    """
    lik = _LIKELIHOOD_WEIGHT.get(str(move.get("likelihood", "MEDIUM")).upper(), 0.6)
    flips = move.get("likely_flips") or []
    damage = 1.0 + len(flips)
    if str(move.get("targets_fault_line", "")).strip().upper() == "NEW CLEAVAGE":
        damage *= 1.25
    return round(lik * damage, 3)


def pick_best_move(opponent: dict) -> dict | None:
    """Select a single opponent's most damaging likely counter-move, or None."""
    moves = opponent.get("moves") or []
    if not moves:
        return None
    return max(moves, key=score_move)


def best_counters(tree: list[dict]) -> list[dict]:
    """For each opponent in the tree, their single best move + score.

    Returns ``[{opponent_id, opponent_name, move, score}]`` sorted by score
    descending — the order in which a campaign would auto-play the rivals' replies.
    """
    out: list[dict] = []
    for opp in tree or []:
        best = pick_best_move(opp)
        if best is None:
            continue
        out.append({
            "opponent_id": opp.get("opponent_id"),
            "opponent_name": opp.get("opponent_name"),
            "move": best,
            "score": score_move(best),
        })
    out.sort(key=lambda x: x["score"], reverse=True)
    return out


# ── Turn-loop scoring (pure over report / turn dicts) ─────────────────────────
#
# The War Room auto-plays an *escalating exchange*: the opening move is cascaded,
# its single most damaging projected counter is promoted to the next real cascade,
# and so on. Unlike the Vulnerability Scan (N independent attacks on the opening
# state), each turn here inherits the pressure the previous turn created.


def turn_reception(report: dict) -> float:
    """Net reception of a turn's move, from the *issuer's* vantage.

    ``supportive% − (hostile% + tense%)`` over the cascade this move produced.
    Positive = the move landed well for whoever played it. Pure over a report dict.
    """
    agg = report.get("aggregate_sentiment") or {}
    supp = float(agg.get("supportive_percent", 0))
    hostile = float(agg.get("hostile_percent", 0))
    tense = float(agg.get("tense_percent", 0))
    return round(supp - (hostile + tense), 1)


def momentum_trajectory(turns: list[dict], player_id: str) -> list[float]:
    """Running board-control from the player's perspective after each turn.

    A move that lands well for the *player* lifts momentum; a move that lands
    well for an *opponent* drives it down — and a backfiring opponent move
    (negative reception) lifts it back.
    """
    momentum = 0.0
    out: list[float] = []
    for turn in turns:
        recep = float(turn.get("reception", 0.0))
        momentum += recep if turn.get("actor_id") == player_id else -recep
        out.append(round(momentum, 1))
    return out


# (threshold, label, severity-level) — first band whose threshold the final
# momentum clears wins. Mirrors the CRITICAL/HIGH/ELEVATED/LOW severity palette.
_BOARD_BANDS = [
    (40.0,  "PLAYER COMMANDS THE BOARD",   "LOW"),
    (10.0,  "PLAYER ON THE FRONT FOOT",    "ELEVATED"),
    (-10.0, "CONTESTED EXCHANGE",          "ELEVATED"),
    (-40.0, "OPPONENTS ON THE FRONT FOOT", "HIGH"),
]


def board_verdict(final_momentum: float) -> dict:
    """Label + severity level for the final board state (player perspective)."""
    for threshold, label, level in _BOARD_BANDS:
        if final_momentum >= threshold:
            return {"label": label, "level": level, "momentum": round(final_momentum, 1)}
    return {"label": "OPPONENTS CONTROL THE BOARD", "level": "CRITICAL", "momentum": round(final_momentum, 1)}


def build_war_board(
    player_id: str,
    player_name: str,
    opening_move: str,
    turns: list[dict],
    rounds_requested: int,
) -> dict:
    """Aggregate the recorded turns into the war board. Pure over turn dicts.

    Each turn already carries its own ``momentum`` (running, player-perspective).
    The *decisive turn* is the one with the steepest single drop in momentum —
    the blow that did the most to swing the board against the player.
    """
    trajectory = [float(t.get("momentum", 0.0)) for t in turns]
    final = trajectory[-1] if trajectory else 0.0

    decisive_turn = None
    worst_delta = 0.0
    prev = 0.0
    for t in turns:
        m = float(t.get("momentum", 0.0))
        delta = m - prev
        if delta < worst_delta:
            worst_delta = delta
            decisive_turn = t.get("turn")
        prev = m

    return {
        "player_id": player_id,
        "player_name": player_name,
        "opening_move": opening_move,
        "rounds_requested": rounds_requested,
        "rounds_played": len(turns),
        "turns": turns,
        "momentum_trajectory": trajectory,
        "final_momentum": round(final, 1),
        "board_verdict": board_verdict(final),
        "decisive_turn": decisive_turn,
        "note": (
            "Adversarial exchange: the opening move is cascaded, its single most damaging "
            "projected counter is auto-promoted to the next real cascade, and so on. Momentum "
            "tracks board control from the player's perspective — each opponent blow that lands "
            "drives it down; one that backfires lifts it back."
        ),
    }


# ── Turn-loop orchestrator (impure — engine + LLM; persistence injected) ──────


def _severe_fault_lines(result: dict) -> list[dict]:
    return [
        fl for fl in (result.get("fault_lines") or [])
        if str(fl.get("severity", "")).upper() in ("CRITICAL", "HIGH")
    ]


def _run_cascade(stimulus: dict, ctx, seed_file: str | None, turn_idx: int, rounds: int,
                 move_text: str, on_progress=None) -> dict:
    """Run one turn's cascade, draining engine events into ``on_progress`` for a
    live war-board feed (mirrors the vulnerability-scan drain loop)."""
    from ..engine.engine import run_simulation

    if not on_progress:
        return run_simulation(stimulus, ctx=ctx, seed_file=seed_file)

    import queue as _queue
    import threading as _threading

    eq: _queue.Queue = _queue.Queue()
    stop_evt = _threading.Event()

    def _drain() -> None:
        agents_done = 0
        agents_total = 0
        while not stop_evt.is_set() or not eq.empty():
            try:
                ev = eq.get(timeout=0.2)
            except _queue.Empty:
                continue
            if ev is None:
                break
            t, d = ev.get("type"), (ev.get("data") or {})
            if t == "tier_start":
                agents_done, agents_total = 0, d.get("agent_count", 0)
                on_progress({
                    "turn": turn_idx, "rounds": rounds, "move": move_text,
                    "tier": d.get("tier"), "tier_name": d.get("tier_name", ""),
                    "tier_agent_count": agents_total, "agents_done": 0,
                    "agent_name": None, "agent_action": None,
                })
            elif t == "agent_start":
                on_progress({
                    "turn": turn_idx, "rounds": rounds, "move": move_text,
                    "tier_agent_count": agents_total, "agents_done": agents_done,
                    "agent_name": d.get("agent_name", ""), "agent_action": "thinking",
                })
            elif t == "agent_result":
                agents_done += 1
                on_progress({
                    "turn": turn_idx, "rounds": rounds, "move": move_text,
                    "tier_agent_count": agents_total, "agents_done": agents_done,
                    "agent_name": d.get("agent_name", ""), "agent_action": d.get("action", "done"),
                })

    drain = _threading.Thread(target=_drain, daemon=True)
    drain.start()
    try:
        return run_simulation(stimulus, ctx=ctx, seed_file=seed_file, event_queue=eq)
    finally:
        stop_evt.set()
        drain.join(timeout=2)


def run_war_room(
    player_id: str,
    opening_move: str,
    agent_map: dict | None = None,
    rounds: int = 3,
    depth: str = "",
    custom_tiers: list[float] | None = None,
    scope: str = "SYSTEM_WIDE",
    seed_file: str | None = None,
    scenario_context: str = "",
    persist: Callable | None = None,
    exclude_types: list[str] | None = None,
    ctx=None,
    on_progress=None,
    on_turn_complete=None,
) -> dict:
    """Auto-play an adversarial wargame: opening player move → most damaging
    projected counter → next counter → … for ``rounds`` turns, each promoted to
    a full cascade.

    COSTS TOKENS — one full simulation per turn, plus one opponent-tree
    projection per turn. ``persist(sim_id, stimulus, result, status)`` stores
    each turn's cascade (None = no persistence). ``on_turn_complete(turn)``
    fires after each turn with a lightweight summary (no raw_reactions).
    """
    from ..engine.engine import load_agents
    from ..vertical.context import get_vertical
    from .opponent_tree import build_opponent_tree

    ctx = ctx or get_vertical()
    if agent_map is None:
        agent_map = {a.id: a for a in load_agents(ctx, seed_file)}

    player = agent_map.get(player_id)
    player_name = getattr(player, "name", player_id) if player else player_id

    all_tiers = sorted(ctx.tier_names)
    if str(depth).upper() == "CUSTOM" and custom_tiers:
        tiers = list(custom_tiers)
    else:
        tiers = [float(t) for t in ctx.manifest.depth_tiers.get(str(depth).upper(), all_tiers)]

    turns: list[dict] = []
    momentum = 0.0

    # Turn 0 is the player's opening move; each later turn is the auto-picked
    # counter from the previous turn's projection.
    move_text = opening_move
    actor_id, actor_name = player_id, player_name
    your_counter = ""  # the opening move has no pre-empt advice

    for t in range(rounds):
        sim_id = f"SIM-WAR-{uuid.uuid4().hex[:8].upper()}"
        stimulus = {
            "id": sim_id,
            "text": move_text,
            "type": "policy",
            "issuing_entity": actor_name,
            "_issuing_entity_id": actor_id,
            "scope": scope,
            "depth": "CUSTOM",
            "custom_tiers": list(tiers),
            "scenario_context": scenario_context,
            "exclude_types": list(exclude_types or []),
            "_war_room": True,
            "_war_player": player_id,
            "_war_turn": t,
            "_no_web": True,
        }
        if on_progress:
            on_progress({"turn": t, "rounds": rounds, "move": move_text,
                         "tier_name": f"Turn {t + 1}/{rounds} — {actor_name} moves…"})

        try:
            result = _run_cascade(stimulus, ctx, seed_file, t, rounds, move_text, on_progress)
        except Exception as exc:
            if persist:
                persist(sim_id, stimulus, None, "error")
            record = {
                "turn": t, "actor_id": actor_id, "actor_name": actor_name,
                "side": "PLAYER" if actor_id == player_id else "OPPONENT",
                "move": move_text, "your_counter": your_counter, "sim_id": sim_id,
                "status": "error", "error": str(exc),
                "reception": 0.0, "momentum": round(momentum, 1),
            }
            turns.append(record)
            if on_turn_complete:
                on_turn_complete(record)
            break

        if persist:
            persist(sim_id, stimulus, result, "complete")

        reception = turn_reception(result)
        momentum += reception if actor_id == player_id else -reception

        outcome = result.get("outcome") or {}
        agg = result.get("aggregate_sentiment") or {}
        severe = _severe_fault_lines(result)

        # Project the opponents' best replies to this turn — the branch point.
        try:
            tree = build_opponent_tree({**result, "stimulus": stimulus}, agent_map, ctx=ctx)
            counters = best_counters(tree)
        except Exception:
            counters = []

        record = {
            "turn": t,
            "actor_id": actor_id,
            "actor_name": actor_name,
            "side": "PLAYER" if actor_id == player_id else "OPPONENT",
            "move": move_text,
            "your_counter": your_counter,
            "sim_id": sim_id,
            "status": "complete",
            "reception": reception,
            "momentum": round(momentum, 1),
            "verdict": outcome.get("verdict", "CONTESTED"),
            "level": outcome.get("level", "ELEVATED"),
            "net_sentiment": outcome.get("net_sentiment", 0.0),
            "supportive_pct": int(agg.get("supportive_percent", 0)),
            "hostile_tense_pct": int(agg.get("hostile_percent", 0)) + int(agg.get("tense_percent", 0)),
            "severe_fault_lines": len(severe),
            "top_fault_line": (severe[0].get("title") if severe else None),
            "fault_lines": [
                {"title": fl.get("title"), "severity": fl.get("severity")}
                for fl in (result.get("fault_lines") or [])[:3]
            ],
            "aggregate_sentiment": agg,
            "next_pick": None,
            "alternatives": [],
            # Full per-segment values so a segment × turn severity matrix can
            # be built downstream, not just the critical-only names.
            "segment_heatmap": [
                {"name": d.get("name"), "segment_id": d.get("segment_id"),
                 "sentiment": d.get("sentiment"), "stability_level": d.get("stability_level")}
                for d in (result.get("segment_heatmap") or [])
            ],
        }

        if counters:
            top = counters[0]
            record["next_pick"] = {
                "opponent_id": top.get("opponent_id"),
                "opponent_name": top.get("opponent_name"),
                "move": top["move"].get("move", ""),
                "likelihood": top["move"].get("likelihood", "MEDIUM"),
                "score": top.get("score", 0.0),
            }
            record["alternatives"] = [
                {"opponent_name": c.get("opponent_name"), "move": c["move"].get("move", ""),
                 "score": c.get("score", 0.0)}
                for c in counters[1:4]
            ]

        turns.append(record)
        if on_turn_complete:
            on_turn_complete(record)

        if not counters:
            break  # the exchange dies — no opponent has a viable reply

        # Promote the auto-picked counter to next turn's real cascade.
        top = counters[0]
        move_text = top["move"].get("move", "")
        actor_id = top.get("opponent_id")
        actor_name = top.get("opponent_name")
        your_counter = top["move"].get("your_counter", "")

    return build_war_board(player_id, player_name, opening_move, turns, rounds)
