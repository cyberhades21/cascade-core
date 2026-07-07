"""
Shared simulation state and SSE helpers.

In-memory state (status/result cache + control flags) lives here so every
router sees the same objects. Durable event streaming is delegated to
``cascade.api.events`` (the SQLite-backed log + live tail); the actual run
is driven by ``cascade.api.worker``.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from typing import Any, AsyncGenerator

from cascade.api import events
from cascade.api.db import store

# ── In-memory stores ──────────────────────────────────────────────────────────

simulations: dict[str, dict] = {}
stop_flags: dict[str, threading.Event] = {}
pause_flags: dict[str, threading.Event] = {}
start_time: float = time.time()

# ── Vertical helpers ──────────────────────────────────────────────────────────


def entity_display_map(ctx) -> dict[str, str]:
    """{entity_id: short label} from the active vertical's issuing entities."""
    result: dict[str, str] = {}
    for e in ctx.manifest.issuing_entities:
        label = e.label
        cuts = [label.find(sep) for sep in (" (", " — ", " - ") if sep in label]
        if cuts:
            label = label[:min(cuts)].strip()
        result[e.id] = label
    return result

# ── Sim lookup ────────────────────────────────────────────────────────────────


def get_sim(sim_id: str) -> dict | None:
    """Return sim from in-memory store first, fall back to DB for past sessions.

    The in-memory record's ``result`` hasn't round-tripped through the DB yet,
    so — unlike the store.get_simulation() fallback below, which stamps this
    automatically — it's missing the synthetic/disclaimer/provenance receipt
    until we attach it here too. ``created_at`` is set once at submission
    (routers/simulations.py) and never mutated, so it's as stable a pin as the
    DB row's created_at for the life of this process.
    """
    if sim_id in simulations:
        sim = simulations[sim_id]
        if sim.get("result") is not None:
            sim = dict(sim)
            sim["result"] = store.attach_provenance(
                sim["result"], sim.get("stimulus") or {}, sim.get("created_at") or 0,
            )
        return sim
    return store.get_simulation(sim_id)


# ── SSE generator ─────────────────────────────────────────────────────────────


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


async def sse_generator(sim_id: str, after_seq: int = 0) -> AsyncGenerator[str, None]:
    """Replay persisted events past ``after_seq``, then follow the live tail.

    Subscribing *before* the replay read closes the gap where a live event could
    land between the two; duplicates (seq already replayed) are filtered out.
    Survives browser reload (client sends ``?after_seq=``) and server restart
    (the log is durable in SQLite).
    """
    sub = events.subscribe(sim_id)
    last = after_seq
    try:
        # 1) Replay everything already persisted.
        for ev in events.read_after(sim_id, after_seq):
            last = ev["seq"]
            yield _sse(ev)
            if ev["type"] == "done":
                return

        # 2) Follow the live tail.
        loop = asyncio.get_event_loop()
        while True:
            try:
                ev = await loop.run_in_executor(None, lambda: sub.get(timeout=0.1))
            except queue.Empty:
                yield ": keepalive\n\n"
                await asyncio.sleep(0.05)
                continue
            if ev["seq"] <= last:
                continue  # already delivered during replay
            last = ev["seq"]
            yield _sse(ev)
            if ev["type"] == "done":
                return
    except Exception as exc:  # pragma: no cover - defensive
        yield _sse({"type": "error", "data": {"message": str(exc)}})
    finally:
        events.unsubscribe(sim_id, sub)
