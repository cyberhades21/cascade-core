"""
In-process simulation worker (broker-free).

``submit`` spawns a daemon thread that runs ``run_simulation`` to completion.
The engine writes events into an :class:`~cascade.api.events.EngineSink`, so
every event is persisted to the durable log and broadcast to live SSE
subscribers as it is produced — no separate pump thread, no broker.

The owning ``simulations`` row is inserted *before* the engine starts, so the
``events`` foreign key is always satisfied and a reconnecting client sees a
durable ``running`` status even mid-run.
"""

from __future__ import annotations

import threading
import time
import traceback

from cascade.api import events
from cascade.api.db import store
from cascade.api.services import sim_service as svc
from cascade.engine.engine import run_simulation
from cascade.vertical.context import get_vertical


def submit(sim_id: str, stimulus: dict) -> None:
    """Schedule a simulation to run in its own daemon thread. Returns at once."""
    t = threading.Thread(
        target=run_job,
        args=(sim_id, stimulus),
        daemon=True,
        name=f"worker-{sim_id}",
    )
    t.start()


def run_job(sim_id: str, stimulus: dict) -> None:
    parent_sim_id = stimulus.get("_parent_sim_id")
    mem = svc.simulations.get(sim_id, {})
    created_at = mem.get("created_at", time.time())
    stop_flag = svc.stop_flags[sim_id]
    pause_flag = svc.pause_flags[sim_id]

    # Persist the row first so the events FK holds and status is durable.
    svc.simulations[sim_id]["status"] = "running"
    try:
        store.save_simulation(sim_id, stimulus, None, "running", parent_sim_id, created_at)
    except Exception:
        traceback.print_exc()

    sink = events.EngineSink(sim_id)
    print(f"\n[cascade] >>> Starting {sim_id}", flush=True)

    try:
        result = run_simulation(
            stimulus,
            ctx=get_vertical(),
            event_queue=sink,
            stop_flag=stop_flag,
            pause_flag=pause_flag,
        )
    except Exception as exc:
        print(f"[cascade] >>> {sim_id} ERROR: {exc}", flush=True)
        print(traceback.format_exc(), flush=True)
        svc.simulations[sim_id].update({"status": "error", "error": str(exc)})
        _save(sim_id, stimulus, None, "error", parent_sim_id, created_at)
        events.append(sim_id, "error", {"message": str(exc)})
        events.append(sim_id, "done", {"status": "error"})
        return

    status = "stopped" if stop_flag.is_set() else "complete"
    svc.simulations[sim_id].update({"status": status, "result": result})
    print(f"[cascade] >>> {sim_id} {status.upper()}", flush=True)
    _save(sim_id, stimulus, result, status, parent_sim_id, created_at)
    events.append(sim_id, "done", {"status": status})


def _save(sim_id, stimulus, result, status, parent_sim_id, created_at) -> None:
    try:
        store.save_simulation(sim_id, stimulus, result, status, parent_sim_id, created_at)
    except Exception:
        traceback.print_exc()
