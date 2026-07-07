from __future__ import annotations

import datetime as dt
import threading
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from cascade.api import events, worker
from cascade.api.db import store
from cascade.api.schemas import (
    DeepSimulateRequest, DeepSimulateResponse,
    OpponentMovesResponse,
    RelensRequest, RelensResponse,
    RerunRequest,
    SimulationControlResponse, SimulationCreatedResponse,
    SimulationDetailResponse, SimulationEventsResponse,
    SimulationHistoryResponse, SimulationListResponse,
    SimulationRequest, SimulationStatusResponse,
)
from cascade.api.deps import get_vertical
from cascade.api.services import sim_service as svc
from cascade.engine.engine import load_agents
from cascade.reporting import report as sim_output

router = APIRouter()


# ── Create / stream / results ─────────────────────────────────────────────────

@router.post("/api/simulations", status_code=202, response_model=SimulationCreatedResponse)
def create_simulation(req: SimulationRequest, ctx=Depends(get_vertical)) -> dict:
    if req.simulation_depth.upper() == "CUSTOM":
        valid_tiers = [t for t in (req.custom_tiers or []) if isinstance(t, (int, float))]
        if not valid_tiers:
            raise HTTPException(
                status_code=400,
                detail="CUSTOM depth requires custom_tiers: non-empty list of tier ids from the vertical manifest.",
            )

    sim_id = f"SIM-{uuid.uuid4().hex[:8].upper()}"
    entity_display = svc.entity_display_map(ctx)
    stimulus = {
        "id": sim_id,
        "text": req.scenario_directive,
        "type": "policy",
        "issuing_entity": entity_display.get(req.issuing_entity, req.issuing_entity),
        "_issuing_entity_id": ctx.issuers.resolve(req.issuing_entity),
        "scope": req.scope,
        "depth": req.simulation_depth,
        "custom_tiers": req.custom_tiers,
        "exclude_types": req.exclude_types or [],
        "external_pressure": req.external_pressure,
        "_perspective": req.acting_for_perspective,
        "_parent_sim_id": req.parent_sim_id,
        "_opponent_tree": req.opponent_tree,
        "scenario_context": req.scenario_context or "",
    }

    svc.stop_flags[sim_id] = threading.Event()
    svc.pause_flags[sim_id] = threading.Event()

    svc.simulations[sim_id] = {
        "id": sim_id,
        "status": "queued",
        "stimulus": stimulus,
        "created_at": time.time(),
        "result": None,
        "parent_sim_id": req.parent_sim_id,
    }

    worker.submit(sim_id, stimulus)

    return {
        "id": sim_id,
        "status": "queued",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "stream_url": f"/api/simulations/{sim_id}/stream",
        "estimated_completion_seconds": {"FAST": 45, "DEEP": 120, "EXHAUSTIVE": 360}.get(req.simulation_depth, 45),
    }


@router.get("/api/simulations/{sim_id}/stream", response_class=StreamingResponse)
async def stream_simulation(sim_id: str, after_seq: int = 0) -> StreamingResponse:
    if svc.get_sim(sim_id) is None:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    return StreamingResponse(
        svc.sse_generator(sim_id, after_seq),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@router.get("/api/simulations/{sim_id}/results", response_model=None)
def get_results(sim_id: str) -> dict:
    sim = svc.get_sim(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    if sim["status"] in ("running", "queued"):
        raise HTTPException(status_code=202, detail="Simulation still running")
    if sim["status"] == "error":
        raise HTTPException(status_code=500, detail=sim.get("error", "Unknown error"))
    if not sim.get("result"):
        if sim["status"] == "stopped":
            raise HTTPException(status_code=202, detail="Simulation stopped — building partial report")
        raise HTTPException(status_code=404, detail="No result data available for this simulation")
    return sim["result"]


@router.get("/api/simulations/{sim_id}/export.pdf", response_class=StreamingResponse)
def export_pdf(sim_id: str, flavor: str = "summary"):
    sim = svc.get_sim(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    if sim["status"] not in ("complete", "stopped"):
        raise HTTPException(
            status_code=409,
            detail=f"Simulation status is '{sim['status']}'; PDF export only available for completed or stopped simulations.",
        )
    if flavor not in {"summary", "comprehensive", "full", "narrative"}:
        raise HTTPException(status_code=400, detail="flavor must be one of: summary, comprehensive, full, narrative")

    from cascade.api.export import render_pdf
    import io
    try:
        pdf_bytes = render_pdf(sim["result"], flavor)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF render failed: {exc}")

    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="cascade_{sim_id}_{flavor}.pdf"',
            "Cache-Control": "no-store",
        },
    )


# ── Status / events / control ─────────────────────────────────────────────────

@router.get("/api/simulations/{sim_id}/status", response_model=SimulationStatusResponse)
def get_status(sim_id: str) -> dict:
    sim = svc.get_sim(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    resp = {"id": sim_id, "status": sim["status"]}
    if sim["status"] == "error":
        resp["error"] = sim.get("error", "Unknown error")
    return resp


@router.get("/api/simulations/{sim_id}/events", response_model=SimulationEventsResponse)
def get_events(sim_id: str, after_seq: int = 0) -> dict:
    if svc.get_sim(sim_id) is None:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    return {"id": sim_id, "events": events.read_after(sim_id, after_seq)}


@router.post("/api/simulations/{sim_id}/stop", response_model=SimulationControlResponse)
def stop_simulation(sim_id: str) -> dict:
    sim = svc.get_sim(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    if sim["status"] not in ("running", "queued"):
        raise HTTPException(status_code=409, detail=f"Simulation is not running (status: {sim['status']})")
    flag = svc.stop_flags.get(sim_id)
    if flag:
        flag.set()
    if sim_id in svc.simulations:
        svc.simulations[sim_id]["status"] = "stopped"
    store.update_status(sim_id, "stopped")
    events.append(sim_id, "phase", {"phase": "STOPPING", "message": "Simulation stopped by user."})
    return {"id": sim_id, "status": "stopped"}


@router.post("/api/simulations/{sim_id}/pause", response_model=SimulationControlResponse)
def pause_simulation(sim_id: str) -> dict:
    sim = svc.get_sim(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    if sim["status"] != "running":
        raise HTTPException(status_code=409, detail=f"Simulation is not running (status: {sim['status']})")
    flag = svc.pause_flags.get(sim_id)
    if not flag:
        raise HTTPException(status_code=409, detail="Pause not available for this simulation")
    flag.set()
    svc.simulations[sim_id]["status"] = "paused"
    store.update_status(sim_id, "paused")
    events.append(sim_id, "phase", {"phase": "PAUSED"})
    return {"id": sim_id, "status": "paused"}


@router.post("/api/simulations/{sim_id}/resume", response_model=SimulationControlResponse)
def resume_simulation(sim_id: str) -> dict:
    sim = svc.get_sim(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    if sim["status"] != "paused":
        raise HTTPException(status_code=409, detail=f"Simulation is not paused (status: {sim['status']})")
    flag = svc.pause_flags.get(sim_id)
    if flag:
        flag.clear()
    svc.simulations[sim_id]["status"] = "running"
    store.update_status(sim_id, "running")
    events.append(sim_id, "phase", {"phase": "RESUMED"})
    return {"id": sim_id, "status": "running"}


# ── List / history / detail ───────────────────────────────────────────────────

@router.get("/api/simulations", response_model=SimulationListResponse)
def list_simulations_endpoint() -> dict:
    db_sims = store.list_simulations(limit=200)
    db_ids = {s["id"] for s in db_sims}
    sims = []
    for s in svc.simulations.values():
        if s["id"] not in db_ids:
            n_fl = 0
            if s["status"] == "complete" and s.get("result"):
                n_fl = len(s["result"].get("fault_lines") or [])
            sims.append({
                "id": s["id"],
                "status": s["status"],
                "fault_lines_count": n_fl,
                "issuing_entity": s["stimulus"].get("issuing_entity"),
                "text": s["stimulus"].get("text", "")[:80],
                "created_at": dt.datetime.fromtimestamp(s["created_at"], tz=dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            })
    for s in db_sims:
        sims.append({
            "id": s["id"],
            "status": s["status"],
            "severity": s.get("severity") or "—",
            "issuing_entity": s.get("issuing_entity"),
            "text": (s.get("text_preview") or "")[:80],
            "created_at": dt.datetime.fromtimestamp(s["created_at"], tz=dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        })
    sims.sort(key=lambda x: x["created_at"], reverse=True)
    return {"simulations": sims, "total": len(sims)}


@router.get("/api/simulations/history", response_model=SimulationHistoryResponse)
def get_simulation_history(
    severity: str | None = None,
    entity: str | None = None,
    from_ts: float | None = None,
    to_ts: float | None = None,
    search: str | None = None,
    perspective: str | None = None,
    status: str | None = None,
    scope: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict:
    sims = store.list_simulations(
        severity=severity, entity=entity, ts_from=from_ts, ts_to=to_ts,
        search=search, perspective=perspective, status=status, scope=scope,
        limit=limit, offset=offset,
    )
    total = store.count_simulations(
        severity=severity, entity=entity, ts_from=from_ts, ts_to=to_ts,
        search=search, perspective=perspective, status=status, scope=scope,
    )
    rows = []
    for s in sims:
        rows.append({
            "id": s["id"],
            "parent_sim_id": s.get("parent_sim_id"),
            "lens_of": s.get("lens_of"),
            "created_at": dt.datetime.fromtimestamp(s["created_at"], tz=dt.timezone.utc).isoformat().replace("+00:00", "Z"),
            "completed_at": (
                dt.datetime.fromtimestamp(s["completed_at"], tz=dt.timezone.utc).isoformat().replace("+00:00", "Z")
                if s.get("completed_at") else None
            ),
            "status": s["status"],
            "severity": s.get("severity"),
            "issuing_entity": s.get("issuing_entity"),
            "scope": s.get("scope"),
            "depth": s.get("depth"),
            "perspective": s.get("perspective"),
            "text": s.get("text_preview") or "",
        })
    return {"simulations": rows, "total": total, "limit": limit, "offset": offset}


@router.get("/api/simulations/{sim_id}", response_model=SimulationDetailResponse)
def get_simulation_detail(sim_id: str) -> dict:
    sim = svc.get_sim(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    return {
        "id": sim["id"],
        "status": sim["status"],
        "parent_sim_id": sim.get("parent_sim_id"),
        "created_at": dt.datetime.fromtimestamp(sim["created_at"], tz=dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "stimulus": sim["stimulus"],
        "result": sim.get("result"),
    }


# ── Rerun / relens / opponent moves / delete ──────────────────────────────────

@router.post("/api/simulations/{sim_id}/rerun", status_code=202, response_model=SimulationCreatedResponse)
def rerun_simulation(sim_id: str, req: RerunRequest) -> dict:
    original = svc.get_sim(sim_id)
    if not original:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    stim = original["stimulus"]
    entity = req.issuing_entity if req.issuing_entity is not None else stim.get("issuing_entity", "")
    merged = SimulationRequest(
        scenario_directive=req.scenario_directive if req.scenario_directive is not None else stim.get("text", ""),
        issuing_entity=entity,
        scope=req.scope if req.scope is not None else stim.get("scope", "state"),
        simulation_depth=req.simulation_depth if req.simulation_depth is not None else stim.get("depth", "FAST"),
        custom_tiers=req.custom_tiers if req.custom_tiers is not None else stim.get("custom_tiers"),
        exclude_types=req.exclude_types if req.exclude_types is not None else stim.get("exclude_types", []),
        external_pressure=req.external_pressure if req.external_pressure is not None else stim.get("external_pressure", False),
        acting_for_perspective=req.acting_for_perspective if req.acting_for_perspective is not None else stim.get("_perspective"),
        parent_sim_id=sim_id,
        scenario_context=req.scenario_context if req.scenario_context is not None else stim.get("scenario_context", ""),
    )
    return create_simulation(merged)


@router.post("/api/simulations/{sim_id}/relens", status_code=201, response_model=RelensResponse)
def relens_simulation(sim_id: str, req: RelensRequest, ctx=Depends(get_vertical)) -> dict:
    original = svc.get_sim(sim_id)
    if not original:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    if original.get("status") != "complete":
        raise HTTPException(status_code=409, detail="Simulation must be complete to regenerate through a lens")
    base_result = original.get("result")
    if not base_result:
        raise HTTPException(status_code=409, detail="No stored result found — cannot regenerate lens")

    root_id = base_result.get("stimulus", {}).get("_lens_of") or sim_id
    new_id = f"SIM-{uuid.uuid4().hex[:8].upper()}"
    new_result = sim_output.regenerate_with_lens(base_result, req.perspective, ctx=ctx)
    new_result["simulation_id"] = new_id
    new_result["risk_banner"]["incident_id"] = new_id
    new_result["stimulus"] = {**new_result["stimulus"], "id": new_id, "_lens_of": root_id}

    store.save_simulation(new_id, new_result["stimulus"], new_result, "complete", parent_sim_id=root_id)
    svc.simulations[new_id] = {
        "id": new_id,
        "status": "complete",
        "stimulus": new_result["stimulus"],
        "created_at": time.time(),
        "result": new_result,
        "parent_sim_id": root_id,
    }
    return {"id": new_id, "lens": req.perspective or "Neutral analyst"}


@router.post("/api/simulations/{sim_id}/opponent-moves", status_code=200, response_model=OpponentMovesResponse)
def generate_opponent_moves(sim_id: str, ctx=Depends(get_vertical)) -> dict:
    sim = svc.get_sim(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    if sim.get("status") != "complete":
        raise HTTPException(status_code=409, detail="Simulation must be complete to generate opponent moves")
    result = sim.get("result")
    if not result:
        raise HTTPException(status_code=409, detail="No stored result found")

    stimulus = sim.get("stimulus") or {}

    try:
        from cascade.analysis.opponent_tree import build_opponent_tree
        agents = load_agents(ctx)
        # Inject stimulus so build_opponent_tree has issuing_entity / _issuing_entity_id
        report_with_stimulus = {**result, "stimulus": stimulus}
        tree = build_opponent_tree(report_with_stimulus, {a.id: a for a in agents}, ctx=ctx)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Opponent tree generation failed: {exc}")

    if not tree:
        raise HTTPException(
            status_code=422,
            detail="No opposing named actors found in this simulation's reactions. "
                   "Try a simulation where the issuing entity faces organised opposition.",
        )

    result["opponent_move_tree"] = tree
    if sim_id in svc.simulations:
        svc.simulations[sim_id]["result"] = result
    try:
        store.save_simulation(sim_id, stimulus, result, "complete", sim.get("parent_sim_id"))
    except Exception:
        pass
    return {"sim_id": sim_id, "opponent_move_tree": tree}


@router.post("/api/simulations/{sim_id}/opponent-moves/simulate", status_code=202, response_model=DeepSimulateResponse)
def deep_simulate_opponent_move(sim_id: str, req: DeepSimulateRequest, ctx=Depends(get_vertical)) -> dict:
    sim = svc.get_sim(sim_id)
    if not sim:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    if sim.get("status") != "complete":
        raise HTTPException(status_code=409, detail="Simulation must be complete")
    result = sim.get("result")
    tree = result.get("opponent_move_tree") if result else None
    if not tree:
        raise HTTPException(status_code=409, detail="No opponent move tree found — run /opponent-moves first")

    opp_idx, move_idx = req.opponent_idx, req.move_idx
    if opp_idx >= len(tree):
        raise HTTPException(status_code=400, detail=f"opponent_idx {opp_idx} out of range (tree has {len(tree)} opponents)")
    opponent = tree[opp_idx]
    moves = opponent.get("moves", [])
    if move_idx >= len(moves):
        raise HTTPException(status_code=400, detail=f"move_idx {move_idx} out of range ({len(moves)} moves)")

    move = moves[move_idx]
    original_stimulus = result.get("stimulus", {})
    opp_entity = opponent["opponent_name"]
    child_id = f"SIM-{uuid.uuid4().hex[:8].upper()}"

    child_stimulus = {
        "id": child_id,
        "text": move["move"],
        "type": "policy",
        "issuing_entity": opp_entity,
        "_issuing_entity_id": ctx.issuers.resolve(opp_entity),
        "scope": original_stimulus.get("scope", "SYSTEM_WIDE"),
        "depth": original_stimulus.get("depth", ""),
        "custom_tiers": original_stimulus.get("custom_tiers"),
        "exclude_types": original_stimulus.get("exclude_types", []),
        "external_pressure": original_stimulus.get("external_pressure", False),
        "_perspective": f"{opp_entity} strategist",
        "_parent_sim_id": sim_id,
        "_opponent_tree": False,
        "_deep_sim_of_move": f"{opp_idx}:{move_idx}",
    }

    svc.stop_flags[child_id] = threading.Event()
    svc.pause_flags[child_id] = threading.Event()
    svc.simulations[child_id] = {
        "id": child_id, "status": "queued", "stimulus": child_stimulus,
        "created_at": time.time(), "result": None, "parent_sim_id": sim_id,
    }

    move["cascade_sim_id"] = child_id
    result["opponent_move_tree"] = tree
    if sim_id in svc.simulations:
        svc.simulations[sim_id]["result"] = result
    try:
        store.save_simulation(sim_id, original_stimulus, result, "complete", sim.get("parent_sim_id"))
    except Exception:
        pass

    worker.submit(child_id, child_stimulus)
    return {
        "parent_sim_id": sim_id, "child_sim_id": child_id,
        "opponent": opp_entity, "move": move["move"],
        "stream_url": f"/api/simulations/{child_id}/stream",
    }


@router.delete("/api/simulations/{sim_id}", status_code=204, response_model=None)
def delete_simulation(sim_id: str) -> None:
    if svc.get_sim(sim_id) is None:
        raise HTTPException(status_code=404, detail=f"Simulation '{sim_id}' not found")
    store.delete_simulation(sim_id)
    events.forget(sim_id)
    svc.simulations.pop(sim_id, None)
    svc.stop_flags.pop(sim_id, None)
    svc.pause_flags.pop(sim_id, None)
