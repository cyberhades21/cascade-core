"""
Council endpoints — an expert-panel judgment of a single policy/statement.

POST launches a background council (a roster of judges scores the proposal,
optionally peer-reviews, then a chairman synthesises); GET polls progress and
returns the verdict report once complete. Mirrors the War Room / Vulnerability
router shape (poll-based, no SSE).
"""

from __future__ import annotations

import datetime as dt
import io

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from cascade.agents.judge import list_rosters, roster_ids
from cascade.api.db import store
from cascade.api.deps import get_vertical
from cascade.api.schemas import (
    CouncilCreatedResponse,
    CouncilRequest,
    CouncilRostersResponse,
    CouncilStatusResponse,
)
from cascade.api.services import council_service
from cascade.council.council import MODES, PLENARY_ID

router = APIRouter()


def _resolve_council(council_id: str) -> tuple[bool, dict | None, str | None]:
    """(found, report, roster_id) from the live registry first, then the durable store.

    Both branches stamp the same provenance receipt (see store.attach_provenance):
    the live-registry report hasn't round-tripped through the DB yet, so it would
    otherwise be missing the synthetic/disclaimer/provenance fields the durable
    path attaches automatically.
    """
    rec = council_service.councils.get(council_id)
    if rec:
        report = store.attach_provenance(
            rec.get("report"), {"policy": rec.get("policy")}, rec.get("created_at") or 0,
        )
        return True, report, rec.get("roster_id")
    row = store.get_report(council_id)
    if row and row.get("kind") == "council":
        return True, row.get("report"), row.get("target_id")
    return False, None, None


@router.get("/api/council/rosters", response_model=CouncilRostersResponse)
def get_council_rosters(ctx=Depends(get_vertical)) -> dict:
    """The selectable judge rosters + the synthetic Full Bench (plenary) entry —
    one sub-tab per item in the UI."""
    rosters = list_rosters(ctx.judges_path)
    total = sum(r.get("size", 0) for r in rosters)
    rosters.append({
        "id": PLENARY_ID,
        "label": "Full Bench",
        "description": "All rosters judge independently, then a meta-chairman reconciles them into one verdict + a cross-bench disagreement map.",
        "size": total,
    })
    return {"rosters": rosters}


@router.post("/api/council", status_code=202, response_model=CouncilCreatedResponse)
def create_council(req: CouncilRequest, ctx=Depends(get_vertical)) -> dict:
    if not req.policy.strip():
        raise HTTPException(status_code=400, detail="policy is required")
    roster_id = (req.roster_id or "analytical").strip()
    plenary = roster_id == PLENARY_ID
    known = roster_ids(ctx.judges_path)
    if not plenary and roster_id not in known:
        raise HTTPException(status_code=400, detail=f"unknown roster_id {roster_id!r}; choose one of {known + [PLENARY_ID]}")
    mode = (req.mode or "RIGOROUS").strip().upper()
    if mode not in MODES:
        raise HTTPException(status_code=400, detail=f"mode must be one of: {', '.join(MODES)}")
    council_id = council_service.submit(
        req.policy.strip(),
        kind=(req.kind or "policy").strip() or "policy",
        roster_id=roster_id,
        mode=mode,
        scenario_context=req.scenario_context or "",
        plenary=plenary,
    )
    return {"council_id": council_id, "status": "queued", "poll_url": f"/api/council/{council_id}"}


@router.get("/api/council/{council_id}", response_model=CouncilStatusResponse)
def get_council(council_id: str) -> dict:
    rec = council_service.councils.get(council_id)
    if rec:
        report = store.attach_provenance(
            rec.get("report"), {"policy": rec.get("policy")}, rec.get("created_at") or 0,
        )
        return {
            "council_id": council_id,
            "roster_id": rec["roster_id"],
            "status": rec["status"],
            "progress": rec.get("progress"),
            "completed_judgments": rec.get("completed_judgments") or [],
            "report": report,
            "error": rec.get("error"),
        }
    # Fall back to the durable store so archived councils render in the existing page.
    row = store.get_report(council_id)
    if row and row.get("kind") == "council":
        return {
            "council_id": council_id,
            "roster_id": row.get("target_id") or "",
            "status": row["status"],
            "progress": None,
            "completed_judgments": (row.get("report") or {}).get("judgments") or [],
            "report": row.get("report"),
            "error": None,
        }
    raise HTTPException(status_code=404, detail=f"council {council_id!r} not found")


@router.get("/api/council/{council_id}/export.pdf", response_class=StreamingResponse)
def export_council_pdf(council_id: str, flavor: str = "full"):
    found, report, _ = _resolve_council(council_id)
    if not found:
        raise HTTPException(status_code=404, detail=f"council {council_id!r} not found")
    if not report:
        raise HTTPException(status_code=409, detail="Council not complete — no verdict to export yet.")
    if flavor not in {"brief", "full"}:
        raise HTTPException(status_code=400, detail="flavor must be one of: brief, full")

    from cascade.api.export import render_council_pdf
    generated = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        pdf_bytes = render_council_pdf(report, flavor, council_id=council_id, generated=generated)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF render failed: {exc}")

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="cascade_council_{council_id}_{flavor}.pdf"',
            "Cache-Control": "no-store",
        },
    )
