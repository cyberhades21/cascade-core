"""Vertical manifest loading, validation, and issuer resolution (synthetic fixture)."""

import pytest
from pydantic import ValidationError

from cascade.vertical.context import get_vertical, VerticalContext
from cascade.vertical.manifest import VerticalManifest

from conftest import SYNTHETIC_VERTICAL


def test_loads_synthetic_manifest():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    m = ctx.manifest
    assert m.name == "synthetic"
    assert set(m.agent_types) == {"leader", "group", "observer"}
    assert ctx.tier_display(1) == "LEADERSHIP"
    assert ctx.tier_display(99) == "TIER 99"  # unknown tier falls back


def test_seed_and_judges_paths_exist():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    assert ctx.seed_path.exists()
    assert ctx.judges_path.exists()
    agents = ctx.load_seed()
    assert len(agents) == 10
    assert {a["type"] for a in agents} == {"leader", "group", "observer"}


def test_type_config_defaults_for_unknown_type():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    cfg = ctx.type_config("nonexistent_type")
    assert cfg.counts_in_population is True
    assert cfg.search_enabled is False
    assert ctx.known_type("nonexistent_type") is False
    assert ctx.known_type("leader") is True


def test_issuer_resolution_alias_id_and_tokens():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    r = ctx.issuers
    assert r.resolve("NORTH") == "leader_north"
    assert r.resolve("Northern Council") == "leader_north"
    assert r.resolve("leader_south") == "leader_south"       # canonical id passthrough
    assert r.resolve("group_miners") == "group_miners"       # typed agent id passthrough
    assert r.resolve("A new SOUTHERN DECREE was posted") == "leader_south"  # token match
    assert r.resolve("completely unknown entity") == ""
    assert r.display("leader_north") == "Northern Council"
    assert r.display("group_miners") == "MINERS"             # cleaned fallback


def test_manifest_requires_tiers_and_types():
    with pytest.raises(ValidationError):
        VerticalManifest.model_validate({"name": "bad", "tiers": [], "agent_types": {}})


def test_get_vertical_env_resolution(monkeypatch):
    monkeypatch.setenv("CASCADE_VERTICAL_DIR", str(SYNTHETIC_VERTICAL))
    ctx = get_vertical()
    assert ctx.manifest.name == "synthetic"


def test_get_vertical_no_selection_raises(monkeypatch):
    monkeypatch.delenv("CASCADE_VERTICAL_DIR", raising=False)
    with pytest.raises(RuntimeError):
        get_vertical()


def test_derived_sensitivity_rules():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    rules = ctx.manifest.derived_sensitivity_rules
    low_resource = next(r for r in rules if r.tag == "resource-strapped")
    assert low_resource.applies(25) is True
    assert low_resource.applies(30) is False
    assert low_resource.applies("not a number") is False


def test_propagation_pairs_map():
    ctx = VerticalContext(SYNTHETIC_VERTICAL)
    pairs = ctx.dampened_pairs()
    assert pairs[("group", "group")] == 0.6
