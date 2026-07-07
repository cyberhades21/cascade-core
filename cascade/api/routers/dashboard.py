from __future__ import annotations

import datetime as dt
import os
import time

from fastapi import APIRouter, Depends

from cascade.api.deps import get_vertical
from cascade.api.db import store
from cascade.api.schemas import DashboardResponse
from cascade.api.services import sim_service as svc
from cascade.engine.engine import load_agents

router = APIRouter()


@router.get("/api/dashboard", response_model=DashboardResponse)
def dashboard(ctx=Depends(get_vertical)) -> dict:
    running = [s for s in svc.simulations.values() if s["status"] == "running"]

    active_sim = None
    if running:
        s = running[0]
        active_sim = {
            "id": s["id"],
            "name": f"Active: {s['id']}",
            "status": "running",
            "description": s["stimulus"].get("text", "")[:120],
            "runtime_seconds": int(time.time() - s["created_at"]),
            "metrics": {"latency_ms": None, "active_agents": None, "fault_lines_count": 0},
        }

    _SEV_COLOR = {"CRITICAL": "#FF3B30", "HIGH": "#E85D24", "ELEVATED": "#FFCC00", "STABLE": "#3B8BD4"}

    db_recent = store.list_simulations(limit=6)
    recent = []
    for s in db_recent:
        result_data = s.get("result") or {}
        fault_lines = result_data.get("fault_lines") or []
        n_fl = len(fault_lines)
        # Derive severity: prefer stored column, else top fault-line severity, else STABLE
        sev = s.get("severity") or (fault_lines[0].get("severity") if fault_lines else None) or "STABLE"
        recent.append({
            "id": s["id"],
            "date": dt.datetime.fromtimestamp(s["created_at"], tz=dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            "title": (s.get("text_preview") or "")[:50],
            "description": (s.get("text_preview") or "")[:120],
            "fault_lines_count": n_fl,
            "severity": sev,
            "severity_color": _SEV_COLOR.get(sev, "#3B8BD4"),
            "status": s["status"],
            "issuing_entity": s.get("issuing_entity", "") or "",
            "depth": s.get("depth") or "FAST",
        })

    if not active_sim and db_recent:
        last = db_recent[0]
        result = last.get("result") or {}
        active_sim = {
            "id": last["id"],
            "name": f"Last: {last['id']}",
            "status": last["status"],
            "description": (last.get("text_preview") or "")[:120],
            "runtime_seconds": 0,
            "metrics": {
                "latency_ms": None,
                "active_agents": len(result.get("raw_reactions", [])),
                "fault_lines_count": len(result.get("fault_lines", [])),
            },
        }

    last_result: dict = {}
    completed_db = store.list_simulations(severity=None, limit=1)
    for s in completed_db:
        if s["status"] == "complete" and s.get("result"):
            last_result = s["result"]
            break

    agents = load_agents(ctx)
    heatmap_type = ctx.manifest.heatmap_type
    segment_agents = [a for a in agents if heatmap_type and a.type == heatmap_type]
    heatmap = []
    for da in segment_agents:
        sent = da.current_sentiment
        for r in last_result.get("raw_reactions", []):
            if r.get("agent_id") == da.id:
                sent = r.get("post_sentiment", da.current_sentiment)
                break
        if sent <= -0.4:
            stab, col = "CRITICAL", "#FF3B30"
        elif sent <= -0.15:
            stab, col = "HIGH", "#E85D24"
        elif sent <= 0.05:
            stab, col = "ELEVATED", "#FFCC00"
        else:
            stab, col = "STABLE", "#3B8BD4"
        heatmap.append({
            "name": da.name,
            "stability_level": stab,
            "color": col,
            "sentiment": round(sent, 3),
            "active_issues": da.attributes.get("active_issues", []),
        })

    return {
        "region": ctx.manifest.branding.product_name,
        "active_simulation": active_sim,
        "recent_simulations": recent,
        "heatmap": {"segments": heatmap},
        "system": {
            "system_time_utc": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            "engine_version": "0.1.0",
            "llm_provider": os.getenv("CASCADE_LLM_PROVIDER", "ollama"),
            "total_agents": len(agents),
        },
    }
