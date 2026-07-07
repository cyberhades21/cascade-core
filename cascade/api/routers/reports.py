"""
Reports endpoints — durable list/detail/delete for aggregate analyses
(Vulnerability Scans + War Rooms). These rows persist the rolled-up exposure
report / war board so the History page survives a server restart.

The live progress endpoints still live on the feature routers
(`/api/vulnerability-scan/{id}`, `/api/war-room/{id}`); this surface is the
archive. ``kind`` filters to one feature ('vulnerability' | 'war_room').
"""

from __future__ import annotations

import datetime as dt

from fastapi import APIRouter, HTTPException

from cascade.api.db import store
from cascade.api.schemas import ReportDetailResponse, ReportListResponse

router = APIRouter()


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).isoformat().replace("+00:00", "Z")


@router.get("/api/reports", response_model=ReportListResponse)
def list_reports_endpoint(
    kind: str | None = None,
    status: str | None = None,
    search: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict:
    rows = store.list_reports(kind=kind, status=status, search=search, limit=limit, offset=offset)
    total = store.count_reports(kind=kind, status=status, search=search)
    items = [
        {**r, "created_at": _iso(r["created_at"]), "completed_at": _iso(r["completed_at"])}
        for r in rows
    ]
    return {"reports": items, "total": total, "limit": limit, "offset": offset}


@router.get("/api/reports/{report_id}", response_model=ReportDetailResponse)
def get_report_endpoint(report_id: str) -> dict:
    rec = store.get_report(report_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"report {report_id!r} not found")
    return {**rec, "created_at": _iso(rec["created_at"]), "completed_at": _iso(rec["completed_at"])}


@router.delete("/api/reports/{report_id}", status_code=204, response_model=None)
def delete_report_endpoint(report_id: str) -> None:
    if store.get_report(report_id) is None:
        raise HTTPException(status_code=404, detail=f"report {report_id!r} not found")
    store.delete_report(report_id)
    # Drop any live in-memory copy too so a re-poll doesn't resurrect it.
    from cascade.api.services import scan_service, war_room_service
    scan_service.scans.pop(report_id, None)
    war_room_service.rooms.pop(report_id, None)
