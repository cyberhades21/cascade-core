"""Opponent tree on the synthetic vertical: lever extraction, opponent
selection, and the deterministic fallback move path (mock LLM returns an
object, not an array → fallback). Plus belief-validator fail-open."""

import cascade.agents.belief_validator as belief_validator
from cascade.agents.base import Agent
from cascade.agents.belief_validator import validate_belief_alignment
from cascade.analysis.opponent_tree import (
    _extract_opponent_levers,
    build_opponent_tree,
)
from cascade.vertical.context import VerticalContext

from conftest import SYNTHETIC_VERTICAL

CTX = VerticalContext(SYNTHETIC_VERTICAL)
AGENT_MAP = {a["id"]: Agent.from_dict(a, CTX) for a in CTX.load_seed()}


def _report():
    return {
        "stimulus": {
            "text": "The Northern Council raises the guild levy by 15%.",
            "issuing_entity": "Northern Council",
            "_issuing_entity_id": "leader_north",
        },
        "fault_lines": [
            {"title": "LEVY REVOLT RISK", "severity": "CRITICAL", "description": "Guilds threaten to withhold dues."},
        ],
        "raw_reactions": [
            # leader_south opposes with high intensity → the opponent
            {"agent_id": "leader_south", "agent_type": "leader", "action": "oppose",
             "intensity": 0.9, "post_sentiment": -0.4},
            # a group opposes too, but groups aren't search-enabled (not "named")
            {"agent_id": "group_farmers", "agent_type": "group", "action": "mobilise",
             "intensity": 0.95, "post_sentiment": -0.5},
            # the issuer itself must never appear as its own opponent
            {"agent_id": "leader_north", "agent_type": "leader", "action": "support",
             "intensity": 0.7, "post_sentiment": 0.4},
        ],
    }


def test_extract_levers_reads_generic_attrs():
    levers = _extract_opponent_levers(AGENT_MAP, "leader_south", CTX)
    assert levers["name"] == "Southern Council"
    assert levers["historical_profile"]            # from the seed
    assert "Northern Council" in levers["rivals"]  # relationship -0.5, displayed via issuers
    assert _extract_opponent_levers(AGENT_MAP, "nope", CTX) == {}


def test_build_tree_selects_named_opponents_only(monkeypatch):
    monkeypatch.setenv("CASCADE_LLM_PROVIDER", "mock")
    tree = build_opponent_tree(_report(), AGENT_MAP, ctx=CTX)
    ids = [t["opponent_id"] for t in tree]
    assert ids == ["leader_south"]          # groups filtered (not search-enabled), issuer excluded
    # Mock returns an object (not an array) → deterministic fallback move built
    moves = tree[0]["moves"]
    assert moves and moves[0]["targets_fault_line"] == "LEVY REVOLT RISK"
    assert moves[0]["projected"] is True
    assert "Southern Council" in moves[0]["move"]


def test_build_tree_empty_without_agent_map():
    assert build_opponent_tree(_report(), None, ctx=CTX) == []


def test_belief_validator_fail_open(monkeypatch):
    def _boom(*a, **k):
        raise RuntimeError("provider down")
    monkeypatch.setattr(belief_validator, "get_llm_response", _boom)

    agent = AGENT_MAP["leader_south"]
    aligned, explanation, hint = validate_belief_alignment(
        agent, {"text": "levy increase", "issuing_entity": "Northern Council"},
        {"action": "oppose", "reason": "r", "public_statement": "p"}, "",
    )
    assert aligned is True                   # fail-open
    assert "validator_error" in explanation
    assert hint is None


def test_belief_validator_flags_contradiction(monkeypatch):
    monkeypatch.setattr(
        belief_validator, "get_llm_response",
        lambda *a, **k: '{"plausible": false, "explanation": "Reverses documented stance.", "regenerate_hint": "The council has always opposed levy increases."}',
    )
    agent = AGENT_MAP["leader_south"]
    aligned, explanation, hint = validate_belief_alignment(
        agent, {"text": "levy increase"}, {"action": "support"}, "",
    )
    assert aligned is False
    assert hint and "opposed levy increases" in hint
