"""
War Room endpoints — auto-played adversarial wargame for an actor.

POST launches a background room (an escalating chain of cascades: opening move →
best projected counter → next counter → …); GET polls progress and returns the
aggregated war board once complete.
"""

from __future__ import annotations

import datetime as dt
import io

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from cascade.api.db import store
from cascade.api.schemas import (
    WarRoomCreatedResponse,
    WarRoomRequest,
    WarRoomStatusResponse,
)
from cascade.api.routers.vulnerability import _validate_custom_tiers
from cascade.api.services import war_room_service

router = APIRouter()


def _resolve_room(room_id: str) -> tuple[bool, dict | None, str | None]:
    """(found, board, player_id) from the live registry first, then the durable store.

    Both branches stamp the same provenance receipt (see store.attach_provenance);
    the live-registry board hasn't round-tripped through the DB yet.
    """
    rec = war_room_service.rooms.get(room_id)
    if rec:
        board = store.attach_provenance(
            rec.get("board"),
            {"player_id": rec.get("player_id"), "opening_move": rec.get("opening_move")},
            rec.get("created_at") or 0,
        )
        return True, board, rec.get("player_id")
    row = store.get_report(room_id)
    if row and row.get("kind") == "war_room":
        return True, row.get("report"), row.get("target_id")
    return False, None, None


@router.post("/api/war-room", status_code=202, response_model=WarRoomCreatedResponse)
def create_war_room(req: WarRoomRequest) -> dict:
    if not req.player_id.strip():
        raise HTTPException(status_code=400, detail="player_id is required")
    if not req.opening_move.strip():
        raise HTTPException(status_code=400, detail="opening_move is required")
    depth = (req.depth or "FAST").upper()
    custom_tiers = _validate_custom_tiers(depth, req.custom_tiers)
    rounds = max(2, min(int(req.rounds), 6))  # cap the exchange — each turn is a full cascade
    room_id = war_room_service.submit(
        req.player_id.strip(),
        req.opening_move.strip(),
        rounds=rounds,
        depth=depth,
        custom_tiers=custom_tiers,
        scope=(req.scope or "SYSTEM_WIDE").upper(),
        scenario_context=req.scenario_context or "",
        exclude_types=req.exclude_types or [],
    )
    return {"room_id": room_id, "status": "queued", "poll_url": f"/api/war-room/{room_id}"}


@router.get("/api/war-room/{room_id}", response_model=WarRoomStatusResponse)
def get_war_room(room_id: str) -> dict:
    rec = war_room_service.rooms.get(room_id)
    if rec:
        board = store.attach_provenance(
            rec.get("board"),
            {"player_id": rec.get("player_id"), "opening_move": rec.get("opening_move")},
            rec.get("created_at") or 0,
        )
        return {
            "room_id": room_id,
            "player_id": rec["player_id"],
            "status": rec["status"],
            "progress": rec.get("progress"),
            "completed_turns": rec.get("completed_turns") or [],
            "board": board,
            "error": rec.get("error"),
        }
    # Fall back to the durable store so archived war rooms render in the existing page.
    row = store.get_report(room_id)
    if row and row.get("kind") == "war_room":
        return {
            "room_id": room_id,
            "player_id": row.get("target_id") or "",
            "status": row["status"],
            "progress": None,
            "completed_turns": [],
            "board": row.get("report"),
            "error": None,
        }
    raise HTTPException(status_code=404, detail=f"war room {room_id!r} not found")


@router.get("/api/war-room/{room_id}/export.pdf", response_class=StreamingResponse)
def export_war_room_pdf(room_id: str, flavor: str = "full"):
    found, board, _ = _resolve_room(room_id)
    if not found:
        raise HTTPException(status_code=404, detail=f"war room {room_id!r} not found")
    if not board:
        raise HTTPException(status_code=409, detail="War room not complete — no war board to export yet.")
    if flavor not in {"brief", "full"}:
        raise HTTPException(status_code=400, detail="flavor must be one of: brief, full")

    from cascade.api.export import render_war_room_pdf
    generated = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        pdf_bytes = render_war_room_pdf(board, flavor, room_id=room_id, generated=generated)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF render failed: {exc}")

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="cascade_warroom_{room_id}_{flavor}.pdf"',
            "Cache-Control": "no-store",
        },
    )
