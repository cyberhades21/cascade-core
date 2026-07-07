"""Durability: the event log (append / read_after / live broadcast), the SSE
generator (replay + dedupe + terminate-on-done), and a full simulation driven
through the worker with the engine faked out — enqueue → durable events → SSE
replay → results → DB persistence — no LLM required."""

from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor

from cascade.api import events
from cascade.api.db import store


# ── Event log unit tests ──────────────────────────────────────────────────────


def _fresh_sim(sim_id: str):
    store.delete_simulation(sim_id)
    events.forget(sim_id)
    store.save_simulation(sim_id, {"text": "unit"}, None, "running")


def test_append_assigns_monotonic_seq_and_read_after():
    sid = "SIM-UT-SEQ"
    _fresh_sim(sid)
    a = events.append(sid, "phase", {"phase": "TIER_1"})
    b = events.append(sid, "agent_reaction", {"agent": "x"})
    assert (a["seq"], b["seq"]) == (1, 2)

    assert [e["type"] for e in events.read_after(sid, 0)] == ["phase", "agent_reaction"]
    assert [e["seq"] for e in events.read_after(sid, 1)] == [2]
    store.delete_simulation(sid)
    events.forget(sid)


def test_live_broadcast_to_subscriber():
    sid = "SIM-UT-LIVE"
    _fresh_sim(sid)
    sub = events.subscribe(sid)
    ev = events.append(sid, "done", {"status": "complete"})
    got = sub.get(timeout=1.0)
    assert got["seq"] == ev["seq"] and got["type"] == "done"
    assert events.is_done(sid)
    events.unsubscribe(sid, sub)
    store.delete_simulation(sid)
    events.forget(sid)


def test_engine_sink_swallows_none_persists_events():
    sid = "SIM-UT-SINK"
    _fresh_sim(sid)
    sink = events.EngineSink(sid)
    sink.put({"type": "phase", "data": {"phase": "A"}, "ts": time.time()})
    sink.put(None)  # terminal sentinel — must NOT be persisted
    sink.put({"type": "phase", "data": {"phase": "B"}, "ts": time.time()})
    rows = events.read_after(sid, 0)
    assert [e["data"]["phase"] for e in rows] == ["A", "B"]
    store.delete_simulation(sid)
    events.forget(sid)


def test_concurrent_writes_keep_seq_unique_and_contiguous():
    sid = "SIM-UT-CONC"
    _fresh_sim(sid)
    sink = events.EngineSink(sid)
    n = 150
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(lambda i: sink.put({"type": "r", "data": {"i": i}, "ts": None}), range(n)))
    seqs = sorted(e["seq"] for e in events.read_after(sid, 0))
    assert seqs == list(range(1, n + 1))
    store.delete_simulation(sid)
    events.forget(sid)


def test_sse_generator_replays_and_terminates_on_done():
    from cascade.api.services import sim_service as svc

    sid = "SIM-UT-SSE"
    _fresh_sim(sid)
    events.append(sid, "phase", {"phase": "TIER_1"})
    events.append(sid, "done", {"status": "complete"})

    async def drain(after_seq=0):
        return [c async for c in svc.sse_generator(sid, after_seq)]

    frames = [c for c in asyncio.run(drain()) if c.startswith("data:")]
    assert len(frames) == 2
    assert json.loads(frames[-1][len("data: "):])["type"] == "done"

    # Reconnect past seq 1 → only the done frame replays.
    frames2 = [c for c in asyncio.run(drain(after_seq=1)) if c.startswith("data:")]
    assert len(frames2) == 1 and "done" in frames2[0]

    store.delete_simulation(sid)
    events.forget(sid)


# ── Full simulation integration (engine faked) ────────────────────────────────


def _fake_run_simulation(stimulus, ctx=None, event_queue=None, stop_flag=None, pause_flag=None):
    """Stand-in for the real engine: emits a couple of events, returns a result."""
    event_queue.put({"type": "phase", "data": {"phase": "TIER_1"}, "ts": time.time()})
    event_queue.put({"type": "agent_reaction", "data": {"agent_id": "group_miners", "action": "SUPPORT"}, "ts": time.time()})
    sid = stimulus.get("id")
    return {
        "simulation_id": sid,
        "risk_banner": {"title": "1 fault line active | 0% hostile+tense agents", "fault_lines_count": 1, "hostile_tense_pct": 0.0, "segments_below_threshold": 0, "incident_id": sid},
        "raw_reactions": [{"agent_id": "group_miners", "action": "SUPPORT", "post_sentiment": 0.2}],
        "fault_lines": [],
        "stimulus": stimulus,
    }


def _wait_status(client, sim_id, target, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get(f"/api/simulations/{sim_id}/status")
        if r.status_code == 200 and r.json()["status"] == target:
            return True
        time.sleep(0.05)
    return False


def test_full_simulation_flow(client, monkeypatch):
    # Fake the engine so the worker path is exercised without an LLM.
    monkeypatch.setattr("cascade.api.worker.run_simulation", _fake_run_simulation)

    r = client.post("/api/simulations", json={
        "scenario_directive": "Test directive for integration.",
        "issuing_entity": "Northern Council",
        "scope": "FEDERATION_WIDE",
    })
    assert r.status_code == 202
    sim_id = r.json()["id"]
    assert r.json()["stream_url"].endswith(f"/{sim_id}/stream")

    assert _wait_status(client, sim_id, "complete"), "worker did not complete in time"

    # Durable event log: phase + agent_reaction + done, monotonic seqs.
    evs = client.get(f"/api/simulations/{sim_id}/events").json()["events"]
    types = [e["type"] for e in evs]
    assert "phase" in types and "agent_reaction" in types and types[-1] == "done"
    assert [e["seq"] for e in evs] == sorted(e["seq"] for e in evs)

    # SSE replay terminates (done already persisted) and ends on the done frame.
    stream = client.get(f"/api/simulations/{sim_id}/stream")
    assert stream.status_code == 200
    data_frames = [ln for ln in stream.text.splitlines() if ln.startswith("data:")]
    assert json.loads(data_frames[-1][len("data: "):])["type"] == "done"

    # Results + persisted detail.
    res = client.get(f"/api/simulations/{sim_id}/results")
    assert res.status_code == 200
    assert res.json()["risk_banner"]["fault_lines_count"] == 1

    detail = client.get(f"/api/simulations/{sim_id}").json()
    assert detail["status"] == "complete" and detail["result"]["simulation_id"] == sim_id

    # Shows up in history.
    hist = client.get("/api/simulations/history").json()["simulations"]
    assert any(h["id"] == sim_id for h in hist)

    # Delete cascades the event rows.
    assert client.delete(f"/api/simulations/{sim_id}").status_code == 204
    assert client.get(f"/api/simulations/{sim_id}").status_code == 404
    assert events.read_after(sim_id, 0) == []


def test_reconnect_replay_with_after_seq(client, monkeypatch):
    monkeypatch.setattr("cascade.api.worker.run_simulation", _fake_run_simulation)
    r = client.post("/api/simulations", json={
        "scenario_directive": "Reconnect replay test.",
        "issuing_entity": "Northern Council",
        "scope": "FEDERATION_WIDE",
    })
    sim_id = r.json()["id"]
    assert _wait_status(client, sim_id, "complete")

    all_evs = client.get(f"/api/simulations/{sim_id}/events").json()["events"]
    # Reconnect after the first event: server returns only later seqs.
    later = client.get(f"/api/simulations/{sim_id}/events?after_seq=1").json()["events"]
    assert [e["seq"] for e in later] == [e["seq"] for e in all_evs if e["seq"] > 1]

    client.delete(f"/api/simulations/{sim_id}")
