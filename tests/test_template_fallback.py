"""Template resolution order: per-type override → vertical → builtin fallback."""

from types import SimpleNamespace

from cascade.vertical.context import VerticalContext

from conftest import SYNTHETIC_VERTICAL


def _agent(**over):
    base = dict(
        id="group_miners",
        tier=2,
        type="group",
        name="Miners Guild",
        attributes={"bloc": "north", "members": 40000, "primary_concern": "extraction rights"},
    )
    base.update(over)
    return SimpleNamespace(**base)


def test_leader_identity_uses_vertical_override():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    leader = _agent(
        id="leader_north", tier=1, type="leader", name="Northern Council",
        attributes={"bloc": "north", "seats": 14, "approval_pct": 61, "resource_score": 72},
    )
    text = ctx.render_block("identity", agent_type="leader", agent=leader)
    # Override template text, not the builtin attribute renderer.
    assert "governing councils" in text
    assert "14 seats" in text


def test_group_identity_falls_back_to_builtin():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    agent = _agent()
    text = ctx.render_block("identity", agent_type="group", agent=agent)
    # Builtin generic renderer: attribute key/value prose.
    assert "Bloc: north" in text
    assert "Members: 40000" in text
    assert "extraction rights" in text


def test_missing_optional_block_renders_empty():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    assert ctx.render_block("no_such_block", agent_type="group", agent=_agent()) == ""


def test_master_frame_builtin_includes_incumbent():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    text = ctx.render_block(
        "master_frame", agent_type="group", agent=_agent(),
        type_display="Guild Bloc",
    )
    assert "Miners Guild" in text
    assert "Northern Council" in text  # incumbent display injected by context


def test_fault_line_policies_render_distinct_text():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    defect = ctx.render_block("fault_line", policy="defect_only")
    amp = ctx.render_block("fault_line", policy="amplification")
    community = ctx.render_block("fault_line", policy="community")
    assert "defect" in defect and "AMPLIFICATION" in amp
    assert community != defect != amp


def test_response_contract_uses_action_vocabulary():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    text = ctx.render_block(
        "response_contract",
        actions=ctx.manifest.actions,
        fault_line_instruction="  \"fault_line\": test instruction\n",
    )
    assert "support | oppose | silent" in text
    assert "test instruction" in text
