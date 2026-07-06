"""Full engine cascade on the synthetic vertical with the mock LLM provider.

No network, no keys: the mock provider returns deterministic reaction JSON,
so these tests exercise the real orchestration path — tier ordering, peer
context, propagation, events, usage tracking, rollup aggregation.
"""

import queue

import pytest

from cascade.agents.base import Agent
from cascade.engine.engine import (
    _evaluate_member_rollup,
    load_agents,
    run_simulation,
)
from cascade.vertical.context import VerticalContext
from cascade.vertical.manifest import Aggregation

from conftest import SYNTHETIC_VERTICAL

CTX = VerticalContext(SYNTHETIC_VERTICAL)


def _stimulus(**over):
    stim = {
        "type": "policy",
        "issuing_entity": "Northern Council",
        "scope": "FEDERATION_WIDE",
        "text": "The Northern Council announces a 15% increase in the annual guild levy.",
        "_no_web": True,
    }
    stim.update(over)
    return stim


def test_load_agents_from_vertical():
    agents = load_agents(CTX)
    assert len(agents) == 10
    assert all(a.vertical is CTX for a in agents)


def test_full_simulation_mock_provider(monkeypatch):
    monkeypatch.setenv("CASCADE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("CASCADE_MEMORY", "off")
    report = run_simulation(_stimulus(), ctx=CTX)

    reactions = report.get("raw_reactions", [])
    assert len(reactions) == 10
    tiers = [r["tier"] for r in reactions]
    assert tiers == sorted(tiers)  # cascade runs tier by tier, in order
    # Issuer canonicalised once on the stimulus
    assert {r["agent_type"] for r in reactions} == {"leader", "group", "observer"}
    # Usage tracking captured mock calls
    usage = report["llm_usage"]["summary"]
    assert usage["calls"] >= 10
    assert usage["cost_usd"] == 0.0  # mock is free


def test_depth_custom_tiers(monkeypatch):
    monkeypatch.setenv("CASCADE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("CASCADE_MEMORY", "off")
    report = run_simulation(
        _stimulus(depth="CUSTOM", custom_tiers=[1]), ctx=CTX
    )
    reactions = report.get("raw_reactions", [])
    assert len(reactions) == 2  # only the two leaders
    assert all(r["tier"] == 1 for r in reactions)


def test_exclude_types(monkeypatch):
    monkeypatch.setenv("CASCADE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("CASCADE_MEMORY", "off")
    report = run_simulation(_stimulus(exclude_types=["observer"]), ctx=CTX)
    assert all(r["agent_type"] != "observer" for r in report["raw_reactions"])


def test_event_stream_shape(monkeypatch):
    monkeypatch.setenv("CASCADE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("CASCADE_MEMORY", "off")
    q: queue.Queue = queue.Queue()
    run_simulation(_stimulus(), ctx=CTX, event_queue=q)

    events = []
    while True:
        item = q.get_nowait()
        if item is None:
            break
        events.append(item)

    types = [e["type"] for e in events]
    assert types[0] == "sim_start"
    assert "tier_start" in types and "tier_complete" in types
    assert "agent_result" in types
    assert types[-1] == "sim_complete"
    # llm_usage events streamed live from the cost tracker callback
    assert "llm_usage" in types


def test_represented_elsewhere_skipped(monkeypatch):
    monkeypatch.setenv("CASCADE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("CASCADE_MEMORY", "off")
    seed = CTX.load_seed()
    seed[3]["attributes"]["represented_elsewhere"] = True  # group_farmers
    import json as _json
    alt = SYNTHETIC_VERTICAL / ".." / "_tmp_seed.json"
    alt = alt.resolve()
    alt.write_text(_json.dumps(seed), encoding="utf-8")
    try:
        report = run_simulation(_stimulus(), ctx=CTX, seed_file=str(alt))
        ids = {r["agent_id"] for r in report["raw_reactions"]}
        assert "group_farmers" not in ids
        assert len(ids) == 9
    finally:
        alt.unlink()


def test_member_rollup_aggregation():
    """Unit-test the generic member-rollup path with a fabricated parent."""
    parent = Agent.from_dict(
        {
            "id": "dept_ops", "tier": 2, "type": "department", "name": "Operations",
            "attributes": {}, "current_sentiment": 0.0,
        },
        CTX,
    )
    # Fake a type config with aggregation by monkeypatching the manifest map.
    CTX.manifest.agent_types["department"] = type(CTX.type_config("group"))(
        aggregation=Aggregation(member_type="employee", membership_attr="department"),
    )
    try:
        context = {
            "tier_reactions": {
                1: [
                    {"agent_id": "emp_a", "agent_type": "employee", "department": "Operations",
                     "sentiment_delta": -0.4, "intensity": 0.6, "action": "oppose", "fault_line": "levy revolt"},
                    {"agent_id": "emp_b", "agent_type": "employee", "department": "Operations",
                     "sentiment_delta": -0.2, "intensity": 0.4, "action": "oppose", "fault_line": "levy revolt"},
                    {"agent_id": "emp_c", "agent_type": "employee", "department": "Elsewhere",
                     "sentiment_delta": 0.5, "intensity": 0.9, "action": "support", "fault_line": None},
                ]
            }
        }
        reaction = _evaluate_member_rollup(parent, _stimulus(), context, None)
        assert reaction is not None
        assert reaction["action"] == "oppose"
        assert reaction["aggregated_from"] == ["emp_a", "emp_b"]  # Elsewhere excluded
        assert reaction["sentiment_delta"] == pytest.approx(-0.3)
        assert reaction["fault_line"] == "levy revolt"  # named by >= 2 members
        assert reaction["consistency"]["basis"] == "aggregate"
    finally:
        del CTX.manifest.agent_types["department"]


def test_rollup_returns_none_without_members():
    parent = Agent.from_dict(
        {"id": "solo", "tier": 2, "type": "group", "name": "Solo", "attributes": {}},
        CTX,
    )
    assert _evaluate_member_rollup(parent, _stimulus(), {"tier_reactions": {}}, None) is None
