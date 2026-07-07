"""Agent prompt assembly + evaluation gates on the synthetic vertical.

Builds real prompts for every synthetic agent and checks structure, template
dispatch, domain-cleanliness, and the mechanical evaluation gates — no LLM.
"""

import json
import re

import pytest

from cascade.agents.base import Agent
from cascade.agents.judge import list_rosters, load_roster
from cascade.vertical.context import VerticalContext

from conftest import SYNTHETIC_VERTICAL

CTX = VerticalContext(SYNTHETIC_VERTICAL)

STIMULUS = {
    "type": "policy",
    "issuing_entity": "Northern Council",
    "scope": "FEDERATION_WIDE",
    "text": "The Northern Council announces a 15% increase in the annual guild levy.",
}


def _agents() -> list[Agent]:
    return [Agent.from_dict(d, CTX) for d in CTX.load_seed()]


def _agent(agent_id: str) -> Agent:
    return next(a for a in _agents() if a.id == agent_id)


def _reaction(**over) -> str:
    base = {
        "sentiment_delta": -0.2,
        "intensity": 0.6,
        "action": "oppose",
        "reason": "This levy squeezes an already thin season.",
        "fault_line": None,
        "internal_conflict": None,
        "public_statement": "The 15% levy increase lands on guilds still recovering — the Miners Guild will contest it at the next assembly.",
        "thought_chain": [
            "A 15% levy on top of two poor seasons directly cuts member income.",
            "The Northern Council counts on our loyalty, which raises the price of silence.",
            "The Farmers Guild will mobilise; being slower costs us the framing.",
            "Our extraction-rights leverage is worth more now than in a calm season.",
        ],
    }
    base.update(over)
    return json.dumps(base)


# ── prompt structure ─────────────────────────────────────────────────────────

def test_every_synthetic_agent_builds_a_prompt():
    for agent in _agents():
        prompt = agent.build_evaluation_prompt(STIMULUS)
        assert agent.name in prompt
        assert "--- STIMULUS ---" in prompt
        assert "Respond ONLY with a JSON object" in prompt
        assert "sentiment_delta" in prompt


def test_block_order_master_frame_first_contract_last():
    prompt = _agent("group_miners").build_evaluation_prompt(STIMULUS)
    frame = prompt.index("Miners Guild")
    stimulus = prompt.index("--- STIMULUS ---")
    contract = prompt.index("Respond ONLY with a JSON object")
    assert frame < stimulus < contract


def test_leader_uses_override_template_group_uses_builtin():
    leader_prompt = _agent("leader_north").build_evaluation_prompt(STIMULUS)
    group_prompt = _agent("group_miners").build_evaluation_prompt(STIMULUS)
    assert "governing councils" in leader_prompt          # vertical override
    assert "Members: 40000" in group_prompt               # builtin attribute renderer


def test_issuer_recognised_and_given_issuer_role():
    prompt = _agent("leader_north").build_evaluation_prompt(STIMULUS)
    assert "YOUR ROLE: ISSUER / DEFENDER" in prompt
    assert "(THIS IS YOU)" in prompt
    reactor_prompt = _agent("group_farmers").build_evaluation_prompt(STIMULUS)
    assert "YOUR ROLE: REACTOR" in reactor_prompt
    assert "Northern Council" in reactor_prompt


def test_prompts_contain_no_source_domain_tokens():
    # Tokens stored reversed so the repo-wide genericity gate (a literal grep
    # for these words) stays clean — this test is the one place they may appear.
    tokens = [t[::-1] for t in ("limat", "kvt", "kmd", "kmdaia", "etsac", "ycneutitsnoc")]
    banned = re.compile("|".join(tokens) + r"|\b" + "alm"[::-1] + r"\b", re.IGNORECASE)
    for agent in _agents():
        prompt = agent.build_evaluation_prompt(STIMULUS)
        hit = banned.search(prompt)
        assert hit is None, f"{agent.id}: leaked domain token {hit.group(0)!r}"


def test_derived_sensitivities_from_manifest_rules():
    prompt = _agent("group_farmers").build_evaluation_prompt(STIMULUS)
    # farmers: resource_score 25 (<30) → resource-strapped
    assert "resource-strapped" in prompt


def test_external_pressure_absent_without_pressure_entity():
    # synthetic manifest declares no pressure_entity_id → block must vanish
    stim = dict(STIMULUS, external_pressure=True)
    prompt = _agent("group_miners").build_evaluation_prompt(stim)
    assert "EXTERNAL PRESSURE" not in prompt


# ── evaluation gates ─────────────────────────────────────────────────────────

def test_evaluate_attaches_metadata_and_faction():
    agent = _agent("group_miners")
    result = agent.evaluate(STIMULUS, _reaction())
    assert result["agent_id"] == "group_miners"
    assert result["faction"] == "north"          # faction_key copied
    assert result["bloc"] == "north"             # reaction_context_attrs copied
    assert 0.0 <= result["confidence"] <= 1.0
    assert result["post_sentiment"] != agent.attributes.get("nonexistent")


def test_parse_failure_yields_flagged_neutral_record():
    result = _agent("group_miners").evaluate(STIMULUS, "not json at all {{{")
    assert result["_parse_failed"] is True
    assert result["sentiment_delta"] == 0.0
    assert result["confidence"] == 0.0


def test_fault_line_banned_tokens_nulled():
    result = _agent("group_miners").evaluate(
        STIMULUS, _reaction(fault_line="lack of TRANSPARENCY in governance")
    )
    assert result["fault_line"] is None


def test_high_intensity_policy_gates_leader_fault_lines():
    # leader has fault_line_policy=high_intensity → weak reactions lose the field
    weak = _agent("leader_south").evaluate(
        STIMULUS, _reaction(action="oppose", intensity=0.3, fault_line="levy revolt risk")
    )
    assert weak["fault_line"] is None
    strong = _agent("leader_south").evaluate(
        STIMULUS, _reaction(action="oppose", intensity=0.8, fault_line="levy revolt risk")
    )
    assert strong["fault_line"] == "levy revolt risk"


def test_loyalist_forced_silent_on_opposing_patron():
    # wardens: rebel 0.10 (<0.15), loyalty to leader_north 0.8 (>=0.5) → silent
    stim = dict(STIMULUS, _issuing_entity_id="leader_north")
    result = _agent("group_wardens").evaluate(stim, _reaction(action="oppose"))
    assert result["action"] == "silent"
    assert result["constraint_applied"]
    assert result["internal_conflict"]           # real view preserved
    assert result["_statement_sanitised"] is True


def test_rebel_not_forced_silent():
    # traders: rebel 0.5 → free to oppose even a semi-aligned issuer
    stim = dict(STIMULUS, _issuing_entity_id="leader_south")
    result = _agent("group_traders").evaluate(stim, _reaction(action="oppose"))
    assert result["action"] == "oppose"


def test_issuer_cannot_oppose_own_announcement():
    stim = dict(STIMULUS, _issuing_entity_id="leader_north")
    result = _agent("leader_north").evaluate(stim, _reaction(action="oppose", intensity=0.8))
    assert result["action"] == "conditional"
    assert "Issuer" in result["constraint_applied"]


# ── judges ────────────────────────────────────────────────────────────────────

def test_judge_rosters_load_from_vertical():
    rosters = list_rosters(CTX.judges_path)
    ids = {r["id"] for r in rosters}
    assert ids == {"analytical", "red_team"}
    judges = load_roster(CTX.judges_path, "analytical")
    assert len(judges) == 2
    assert all(j.mandate for j in judges)
    with pytest.raises(KeyError):
        load_roster(CTX.judges_path, "nope")
