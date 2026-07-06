"""Reporting layer on the synthetic vertical: contract keys, anomaly detectors,
outcome logic, text helpers. Mock provider only — no network.
"""

import pytest

from cascade.engine.engine import run_simulation
from cascade.reporting.anomalies import (
    _cross_pressure_anomalies,
    _latent_dissent_anomalies,
    _segment_outlier_anomalies,
    _suppressed_shift_anomalies,
    extract_anomalies_structured,
)
from cascade.reporting.cli_summary import format_cli_summary
from cascade.reporting.report import (
    _clip_clean,
    _compute_outcome,
    _severity,
    _split_into_bullets,
    _strip_agent_voice,
    build_report,
    regenerate_with_lens,
)
from cascade.vertical.context import VerticalContext

from conftest import SYNTHETIC_VERTICAL

CTX = VerticalContext(SYNTHETIC_VERTICAL)

# Contract keys every simulation report must carry (docs/REPORT_CONTRACT.md).
CONTRACT_KEYS = {
    "simulation_id", "timestamp", "stimulus", "risk_banner", "aggregate_sentiment",
    "outcome", "high_variance_agents", "fault_lines", "sub_threshold_signals",
    "segment_heatmap", "recommended_action", "narrative", "raw_reactions",
    "propagation_log", "key_anomalies", "key_anomalies_structured", "segment_stats",
    "brief_extras", "narrative_intelligence", "headline_stat", "closing_case",
    "vertical_sections", "voice",
}


def _full_report(monkeypatch):
    monkeypatch.setenv("CASCADE_LLM_PROVIDER", "mock")
    monkeypatch.setenv("CASCADE_MEMORY", "off")
    return run_simulation(
        {
            "type": "policy",
            "issuing_entity": "Northern Council",
            "scope": "FEDERATION_WIDE",
            "text": "The Northern Council announces a 15% increase in the annual guild levy.",
            "_no_web": True,
        },
        ctx=CTX,
    )


def test_report_contract_keys(monkeypatch):
    report = _full_report(monkeypatch)
    missing = CONTRACT_KEYS - set(report)
    assert not missing, f"report missing contract keys: {missing}"
    # Mock narrative payload lacks the narrative keys → deterministic fallback kicks in
    assert report["narrative"]["overview"]
    assert isinstance(report["narrative"]["action_items"], list)
    # Percentages are sane
    agg = report["aggregate_sentiment"]
    assert 90 <= sum(agg[k] for k in ("hostile_percent", "tense_percent", "passive_percent", "supportive_percent")) <= 110
    # Voice block attached (deterministic parts, LLM disabled by conftest)
    assert report["voice"]["bottom_line"]


def test_report_cli_summary_renders(monkeypatch):
    report = _full_report(monkeypatch)
    text = format_cli_summary(report)
    assert "CASCADE SIMULATION REPORT" in text
    assert report["simulation_id"] in text


def test_regenerate_with_lens_smoke(monkeypatch):
    report = _full_report(monkeypatch)
    relensed = regenerate_with_lens(report, "Northern Council strategist", ctx=CTX)
    assert relensed["_lens"] == "Northern Council strategist"
    assert relensed["narrative"]["overview"]
    # Cascade data reused, not re-run
    assert relensed["raw_reactions"] == report["raw_reactions"]


def test_parse_failures_suppressed_from_report():
    reactions = [
        {"agent_id": "a", "agent_name": "A", "agent_type": "leader", "tier": 1,
         "post_sentiment": 0.2, "pre_sentiment": 0.0, "intensity": 0.5, "action": "support"},
        {"agent_id": "b", "agent_name": "B", "agent_type": "group", "tier": 2,
         "_parse_failed": True, "post_sentiment": 0.0, "pre_sentiment": 0.0, "intensity": 0.0},
    ]
    report = build_report("SIM-T", {"text": "t"}, reactions, [], ctx=CTX)
    assert len(report["raw_reactions"]) == 1
    assert report["_internal_diagnostics"]["parse_failures_suppressed"] == 1


# ── anomaly detectors ─────────────────────────────────────────────────────────

def test_segment_outlier_detector():
    heatmap = [{"name": f"S{i}", "sentiment": v} for i, v in
               enumerate([0.0, 0.02, -0.01, 0.01, 0.0, -0.02, 0.0, -0.5])]
    out = _segment_outlier_anomalies(heatmap)
    assert out and out[0]["kind"] == "segment_outlier"
    assert "S7" in out[0]["text"]


def test_segment_outlier_suppressed_on_flat_run():
    heatmap = [{"name": f"S{i}", "sentiment": v} for i, v in
               enumerate([0.0, 0.01, -0.01, 0.02, 0.0, -0.02, 0.01, -0.05])]
    assert _segment_outlier_anomalies(heatmap) == []


def test_cross_pressure_detector():
    reactions = [{
        "agent_id": "x", "agent_name": "X", "intensity": 0.8, "action": "oppose",
        "internal_conflict": "Privately fears the levy will gut member income.",
        "loyalty_scores": {"leader_north": 0.9}, "faction": "north",
    }]
    out = _cross_pressure_anomalies(reactions)
    assert out and out[0]["kind"] == "cross_pressure"
    assert "X" in out[0]["text"]


def test_cross_pressure_skips_aggregates_and_consistent_actors():
    consistent = [{
        "agent_id": "y", "agent_name": "Y", "intensity": 0.9, "action": "support",
        "internal_conflict": "minor nuance", "loyalty_scores": {"leader_north": 0.9},
    }]
    assert _cross_pressure_anomalies(consistent) == []
    rollup = [{
        "agent_id": "z", "agent_name": "Z", "intensity": 0.9, "action": "oppose",
        "internal_conflict": "conflict", "loyalty_scores": {"leader_north": 0.9},
        "aggregated_from": ["a", "b"],
    }]
    assert _cross_pressure_anomalies(rollup) == []


def test_latent_dissent_by_faction():
    reactions = [
        {"agent_id": f"g{i}", "agent_name": f"G{i}", "faction": "south",
         "internal_conflict": "worried", "rebel_tendency": 0.5}
        for i in range(4)
    ]
    out = _latent_dissent_anomalies(reactions)
    assert out and out[0]["kind"] == "latent_dissent"
    assert out[0]["faction"] == "south"
    assert out[0]["metrics"]["risk"] == "high"  # 4 × 0.5 rebel weight = 2.0


def test_suppressed_shift_detector():
    reactions = [{
        "agent_id": "w", "agent_name": "W", "constraint_applied": "silenced",
        "pre_sentiment": 0.3, "post_sentiment": -0.3,
    }]
    out = _suppressed_shift_anomalies(reactions)
    assert out and out[0]["kind"] == "suppressed_shift"


def test_extra_detectors_module_failure_is_tolerated():
    # Nonexistent extension module must not break anomaly extraction.
    CTX.manifest.extra_detectors_module = "no.such.module"
    try:
        out = extract_anomalies_structured([], [], CTX)
        assert out == []
    finally:
        CTX.manifest.extra_detectors_module = ""


# ── pure helpers ──────────────────────────────────────────────────────────────

def test_severity_bands():
    assert _severity(0.9)[0] == "CRITICAL"
    assert _severity(0.6)[0] == "HIGH"
    assert _severity(0.35)[0] == "ELEVATED"
    assert _severity(0.1)[0] == "LOW"


def test_strip_agent_voice():
    assert _strip_agent_voice("As a guild delegate representing the north, I cannot back this.", "Miners Guild"
                              ).startswith("Miners Guild:")
    assert _strip_agent_voice("I will not support the levy.", "Miners Guild").startswith("Miners Guild:")
    assert _strip_agent_voice("The levy lands badly.", "Miners Guild") == "The levy lands badly."


def test_clip_clean_sentence_boundary():
    text = "First sentence is here. Second sentence is much longer and will be cut off somewhere."
    out = _clip_clean(text, limit=40)
    assert out.startswith("First sentence is here.")
    assert out.endswith("…")


def test_split_into_bullets_preserves_initials():
    text = "Chair G. Harlan objected. The vote was delayed; the charter stands."
    bullets = _split_into_bullets(text)
    assert bullets[0] == "Chair G. Harlan objected."
    assert len(bullets) == 3


def test_compute_outcome_verdicts():
    fl_crit = [{"severity": "CRITICAL", "severity_index": 9.0}]
    backfire = _compute_outcome(
        {"supportive_percent": 10, "tense_percent": 25, "hostile_percent": 30},
        fl_crit, [], [], [{"post_sentiment": -0.5}])
    assert backfire["verdict"] == "BACKFIRES" and backfire["level"] == "CRITICAL"

    holds = _compute_outcome(
        {"supportive_percent": 60, "tense_percent": 5, "hostile_percent": 5},
        [], [], [], [{"post_sentiment": 0.7}])
    assert holds["verdict"] == "HOLDS"

    split = _compute_outcome(
        {"supportive_percent": 30, "tense_percent": 20, "hostile_percent": 20},
        [], [], [], [{"post_sentiment": 0.0}])
    assert split["verdict"] == "SPLITS THE NETWORK"
