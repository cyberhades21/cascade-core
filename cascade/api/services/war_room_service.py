"""
War-room worker + in-memory registry (broker-free, mirrors ``scan_service``).

A war room is an *escalating chain of full cascades* — one per turn — so it gets
its own daemon thread and a small in-memory job registry. Each turn's cascade is
persisted to the durable store by ``run_war_room`` (tagged ``_war_room``); the
aggregated war board lives in ``rooms[room_id]["board"]`` for polling.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid

# room_id → {id, player_id, opening_move, status, rounds, depth, scope,
#            scenario_context, exclude_types, progress, completed_turns, board, error, created_at}
rooms: dict[str, dict] = {}


def submit(
    player_id: str,
    opening_move: str,
    rounds: int = 3,
    depth: str = "FAST",
    custom_tiers: list[float] | None = None,
    scope: str = "SYSTEM_WIDE",
    scenario_context: str = "",
    exclude_types: list[str] | None = None,
) -> str:
    """Schedule a war room in its own daemon thread. Returns the room id."""
    room_id = f"WAR-{uuid.uuid4().hex[:8].upper()}"
    rooms[room_id] = {
        "id": room_id,
        "player_id": player_id,
        "opening_move": opening_move,
        "status": "queued",
        "rounds": rounds,
        "depth": depth,
        "custom_tiers": custom_tiers,
        "scope": scope,
        "scenario_context": scenario_context,
        "exclude_types": list(exclude_types or []),
        "progress": {"turn": 0, "rounds": rounds, "move": opening_move},
        "completed_turns": [],
        "board": None,
        "error": None,
        "created_at": time.time(),
    }
    threading.Thread(
        target=_run_job, args=(room_id,), daemon=True, name=f"warroom-{room_id}"
    ).start()
    return room_id


def _run_job(room_id: str) -> None:
    from cascade.analysis.war_room import run_war_room

    rec = rooms[room_id]
    rec["status"] = "running"

    def _progress(p: dict) -> None:
        rec["progress"] = p

    def _turn_complete(turn: dict) -> None:
        rec["completed_turns"].append(turn)

    try:
        from cascade.api.db import store as _store

        board = run_war_room(
            rec["player_id"],
            rec["opening_move"],
            rounds=rec["rounds"],
            depth=rec["depth"],
            custom_tiers=rec.get("custom_tiers"),
            scope=rec["scope"],
            scenario_context=rec["scenario_context"],
            exclude_types=rec.get("exclude_types"),
            persist=_store.save_simulation,
            on_progress=_progress,
            on_turn_complete=_turn_complete,
        )
        rec.update({"status": "complete", "board": board})
        _persist(rec, board)
    except Exception as exc:  # pragma: no cover - defensive
        traceback.print_exc()
        rec.update({"status": "error", "error": str(exc)})
        _persist(rec, None)


def _persist(rec: dict, board: dict | None) -> None:
    """Save the rolled-up war board to the durable store so it survives a restart
    and shows in History. Never let a persistence failure crash the job."""
    try:
        from cascade.api.db import store

        target_name = (board or {}).get("player_name") or rec["player_id"]
        opening = rec.get("opening_move", "")
        if board:
            verdict = (board.get("board_verdict") or {}).get("label", "")
            headline = f"{verdict} · momentum {board.get('final_momentum', 0)}"
        else:
            headline = "war room failed"
        store.save_report(
            rec["id"],
            kind="war_room",
            status=rec["status"],
            target_id=rec["player_id"],
            target_name=target_name,
            title=opening,
            headline=headline,
            depth=rec.get("depth"),
            request={
                "player_id": rec["player_id"],
                "opening_move": opening,
                "rounds": rec.get("rounds"),
                "depth": rec.get("depth"),
                "custom_tiers": rec.get("custom_tiers"),
                "scope": rec.get("scope"),
                "scenario_context": rec.get("scenario_context"),
                "exclude_types": rec.get("exclude_types", []),
            },
            report_data=board,
            created_at=rec.get("created_at"),
        )
    except Exception:  # pragma: no cover - defensive
        traceback.print_exc()
