"""
Durable SSE event log + in-process live tail (broker-free).

Every simulation event is (a) appended to the SQLite ``events`` table for
durability and (b) broadcast to any live SSE subscribers in this process.
Clients replay missed rows via ``read_after(seq)`` on (re)connect, then follow
the live tail — so a browser reload or even a server restart never loses events.

The public surface is intentionally narrow — ``append`` / ``read_after`` /
``subscribe`` — so the backend can later swap to Postgres ``LISTEN/NOTIFY``
(a cross-process bus) without touching routers or the worker.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from typing import Any

import sqlalchemy as sa

from .db.models import events as events_t
from .db.session import engine


class _Hub:
    """Per-sim live fan-out + seq bookkeeping. In-memory, single process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: dict[str, list[queue.Queue]] = {}
        self._max_seq: dict[str, int] = {}
        self._done: set[str] = set()

    def next_seq(self, sim_id: str) -> int:
        """Assign the next monotonic seq for a sim (seeded from DB on first use)."""
        with self._lock:
            if sim_id not in self._max_seq:
                self._max_seq[sim_id] = _db_max_seq(sim_id)
            self._max_seq[sim_id] += 1
            return self._max_seq[sim_id]

    def mark_done(self, sim_id: str) -> None:
        with self._lock:
            self._done.add(sim_id)

    def is_done(self, sim_id: str) -> bool:
        with self._lock:
            return sim_id in self._done

    def subscribe(self, sim_id: str) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._lock:
            self._subs.setdefault(sim_id, []).append(q)
        return q

    def unsubscribe(self, sim_id: str, q: queue.Queue) -> None:
        with self._lock:
            subs = self._subs.get(sim_id)
            if subs and q in subs:
                subs.remove(q)
                if not subs:
                    self._subs.pop(sim_id, None)

    def broadcast(self, sim_id: str, payload: dict) -> None:
        with self._lock:
            targets = list(self._subs.get(sim_id, []))
        for q in targets:
            q.put(payload)

    def forget(self, sim_id: str) -> None:
        with self._lock:
            self._subs.pop(sim_id, None)
            self._max_seq.pop(sim_id, None)
            self._done.discard(sim_id)


_hub = _Hub()


def _db_max_seq(sim_id: str) -> int:
    with engine.connect() as conn:
        v = conn.execute(
            sa.select(sa.func.max(events_t.c.seq)).where(events_t.c.sim_id == sim_id)
        ).scalar()
    return v or 0


# ── Public interface ──────────────────────────────────────────────────────────


def append(sim_id: str, event_type: str, data: dict | None = None, ts: float | None = None) -> dict:
    """Persist one event and broadcast it to live subscribers.

    Returns the full payload (including its assigned ``seq``). The owning
    simulation row MUST already exist (FK), so the worker inserts it before
    emitting any event.
    """
    data = data or {}
    ts = ts if ts is not None else time.time()
    seq = _hub.next_seq(sim_id)
    if event_type == "done":
        _hub.mark_done(sim_id)

    with engine.begin() as conn:
        conn.execute(
            sa.insert(events_t).values(
                sim_id=sim_id,
                seq=seq,
                event_type=event_type,
                data_json=json.dumps(data),
                ts=ts,
            )
        )

    payload = {"seq": seq, "type": event_type, "data": data, "ts": ts}
    _hub.broadcast(sim_id, payload)
    return payload


def read_after(sim_id: str, after_seq: int = 0) -> list[dict]:
    """Return persisted events for a sim with ``seq > after_seq``, in order."""
    stmt = (
        sa.select(events_t)
        .where(events_t.c.sim_id == sim_id, events_t.c.seq > after_seq)
        .order_by(events_t.c.seq)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    return [
        {
            "seq": r["seq"],
            "type": r["event_type"],
            "data": json.loads(r["data_json"]),
            "ts": r["ts"],
        }
        for r in rows
    ]


def subscribe(sim_id: str) -> queue.Queue:
    """Register a live tail. Pair every call with :func:`unsubscribe`."""
    return _hub.subscribe(sim_id)


def unsubscribe(sim_id: str, q: queue.Queue) -> None:
    _hub.unsubscribe(sim_id, q)


def is_done(sim_id: str) -> bool:
    return _hub.is_done(sim_id)


def forget(sim_id: str) -> None:
    """Drop in-memory bus state for a sim (call after deleting it)."""
    _hub.forget(sim_id)


class EngineSink:
    """Write-only object the engine treats as its ``queue.Queue``.

    The engine only ever ``.put``s events (verified — it never reads), so we
    intercept each put: real events are persisted + broadcast via :func:`append`;
    the terminal ``None`` sentinel is swallowed (the worker finalizes the run).
    Thread-safe because :func:`append` serializes seq assignment, so the engine's
    internal worker pool can emit concurrently.
    """

    __slots__ = ("sim_id",)

    def __init__(self, sim_id: str) -> None:
        self.sim_id = sim_id

    def put(self, item: Any, *args: Any, **kwargs: Any) -> None:
        if item is None:
            return
        append(
            self.sim_id,
            item.get("type", "event"),
            item.get("data", {}),
            item.get("ts"),
        )
