"""Tests for the grounded voice layer (cascade/engine/voice.py).

Covers the deterministic phrase-maps, the guaranteed uncertainty phrasing
(chairman override), the anti-fabrication entity guard (including vertical
safe-vocab), the LLM-failure fallback, and — the load-bearing one — the
"nothing to say" property: when the facts support no aside,
``aside`` / ``contrarian_read`` come back EMPTY, never generic.

The single grounded LLM call is monkeypatched at ``cascade.llm.provider``;
no real model, no engine, no store.
"""

import cascade.llm.provider as provider
from cascade.engine.voice import (
    build_voice_council,
    build_voice_sim,
    dispersion_to_plain,
    pct_to_plain,
    severity_to_plain,
    soundness_to_plain,
    strip_ungrounded,
)


# ── deterministic phrase-maps ─────────────────────────────────────────────────

def test_pct_to_plain_bands():
    assert pct_to_plain(0) == "almost none"
    assert pct_to_plain(50) == "about half"
    assert pct_to_plain(80) == "the large majority"
    assert pct_to_plain(95) == "almost the entire network"


def test_severity_to_plain_bands():
    assert severity_to_plain(9) == "very high risk"
    assert severity_to_plain(6.5) == "high risk"
    assert severity_to_plain(1) == "low risk"


def test_soundness_to_plain_bands():
    assert soundness_to_plain(80) == "stands on solid ground"
    assert soundness_to_plain(50) == "shaky — real flaws to fix"
    assert soundness_to_plain(20) == "fundamentally broken"


def test_dispersion_to_plain_uses_band():
    assert dispersion_to_plain(5, "HIGH") == "the panel was tightly aligned"
    assert dispersion_to_plain(25, "LOW") == "the panel was genuinely divided"


# ── anti-fabrication entity guard (backstop) ──────────────────────────────────

def test_strip_ungrounded_drops_fabricated_name_keeps_grounded():
    allow = {"NC", "Farmers Guild", "LEVY SPLIT"}
    text = "NC loses control of the framing. Ashok Kumar Gupta will object loudly."
    out = strip_ungrounded(text, allow)
    assert "NC loses control of the framing." in out
    assert "Ashok" not in out and "Gupta" not in out


def test_strip_ungrounded_keeps_known_multiword_entity():
    allow = {"Farmers Guild"}
    text = "Worth noting — the Farmers Guild could flip."
    assert strip_ungrounded(text, allow) == text


def test_strip_ungrounded_safe_vocab_extends_allowlist():
    # A domain word absent from the allow set survives via the vertical's safe vocab.
    text = "The Guildhall will not ratify this."
    assert strip_ungrounded(text, set()) == ""                       # dropped without vocab
    assert strip_ungrounded(text, set(), safe_vocab=["Guildhall"]) == text


def test_strip_ungrounded_empty_input():
    assert strip_ungrounded("", {"NC"}) == ""


# ── fixtures ──────────────────────────────────────────────────────────────────

def _sim_report():
    return {
        "stimulus": {"text": "Free transit for all guild members", "issuing_entity": "Northern Council"},
        "raw_reactions": [
            {"agent_name": "Farmers Guild", "faction": "south", "fault_line": "levy_backlash"},
            {"agent_name": "Miners Guild", "faction": "north", "fault_line": "budget_strain"},
            {"agent_name": "Miners Guild", "faction": "north", "fault_line": "budget_strain"},
        ],
        "fault_lines": [
            {"title": "LEVY BACKLASH", "description": "Farmers friction", "severity": "CRITICAL",
             "severity_index": 8.2, "triggered_by_agent": "Farmers Guild"},
            {"title": "BUDGET STRAIN", "description": "treasury pressure", "severity": "HIGH",
             "severity_index": 6.1, "triggered_by_agent": "Miners Guild"},
        ],
        "segment_heatmap": [{"name": "Trade Towns"}],
        "narrative": {"entity_summaries": [{"name": "Farmers Guild"}], "action_items": [
            {"target": "Farmers Guild", "action": "Pre-brief guild leadership before rollout"}]},
        "aggregate_sentiment": {"supportive_percent": 40, "tense_percent": 22, "hostile_percent": 18},
        "outcome": {"verdict": "SPLITS THE NETWORK", "most_volatile_bloc": "Farmers Guild"},
        "narrative_intelligence": {
            "divergence": [{"agent_name": "Miners Guild", "party": "",
                            "public_statement": "fully on board", "internal_conflict": "worried about cost",
                            "risk_label": "suppressed—backchannel exposure"}],
            "divergence_summary": {"total": 1},
        },
        "_internal_diagnostics": {"parse_failures_suppressed": 2},
    }


def _council_report(**over):
    rep = {
        "policy": "Waive guild levies before the season",
        "roster_label": "Analytical Panel",
        "judgments": [
            {"judge_name": "Coalition Arithmetic", "axis": "coalition", "verdict": "REVISE",
             "score": 55, "fix": "Cap the waiver at small guilds", "key_risk": "treasury blowout"},
        ],
        "redline": [{"fix": "Cap the waiver at small guilds", "rationale": "fiscal", "raised_by": "Coalition Arithmetic"}],
        "roster_breakdown": [],
        "strongest_dissent": "The waiver rewards defaulters over honest members.",
        "soundness_score": 58,
        "verdict_tally": {"APPROVE": 1, "REVISE": 2, "KILL": 0},
        "score_dispersion": 7.0,
        "confidence": "HIGH",
        "consensus_verdict": "REVISE",
        "chairman_disagrees_with_panel": False,
        "headline": "Panel returns REVISE at 58/100 — fix the targeting first.",
    }
    rep.update(over)
    return rep


# ── guaranteed uncertainty phrasing ───────────────────────────────────────────

def test_council_confidence_note_flags_chair_override(monkeypatch):
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "1")
    monkeypatch.setattr(provider, "get_llm_response", lambda *a, **k: '{"bottom_line":"x","aside":"","contrarian_read":""}')
    voice = build_voice_council(_council_report(chairman_disagrees_with_panel=True))
    assert "chair overrode" in voice["confidence_note"].lower()


def test_council_confidence_note_present_without_signals(monkeypatch):
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "1")
    monkeypatch.setattr(provider, "get_llm_response", lambda *a, **k: '{"bottom_line":"x","aside":"","contrarian_read":""}')
    voice = build_voice_council(_council_report())
    # No override / no split → still a deterministic, non-empty note.
    assert voice["confidence_note"]
    assert "chair overrode" not in voice["confidence_note"].lower()


def test_sim_confidence_note_flags_dropped_and_divergence(monkeypatch):
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "1")
    monkeypatch.setattr(provider, "get_llm_response", lambda *a, **k: '{"bottom_line":"x","aside":"","contrarian_read":""}')
    voice = build_voice_sim(_sim_report())
    note = voice["confidence_note"].lower()
    assert "failed to parse" in note          # parse_failures_suppressed = 2
    assert "single actor" in note             # LEVY BACKLASH cited once
    assert "publicly" in note                 # divergence total = 1


# ── LLM-failure fallback ──────────────────────────────────────────────────────

def test_fallback_when_llm_raises(monkeypatch):
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "1")
    def _boom(*a, **k):
        raise RuntimeError("provider down")
    monkeypatch.setattr(provider, "get_llm_response", _boom)

    voice = build_voice_sim(_sim_report())
    assert voice["bottom_line"].startswith("Bottom line —")  # deterministic fallback present
    assert voice["human_metrics"]                            # deterministic, present
    assert voice["confidence_note"]                          # deterministic, present
    assert voice["aside"] == "" and voice["contrarian_read"] == ""  # never back-filled


# ── grounding integration: fabricated content stripped ────────────────────────

def test_fabricated_aside_is_stripped(monkeypatch):
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "1")
    payload = (
        '{"bottom_line": "Bottom line — this splits the network.",'
        ' "aside": "Ashok Kumar Gupta flagged packaged foods twice last year.",'
        ' "contrarian_read": ""}'
    )
    monkeypatch.setattr(provider, "get_llm_response", lambda *a, **k: payload)
    voice = build_voice_sim(_sim_report())
    assert "Ashok" not in voice["aside"]
    assert voice["aside"] == ""                              # nothing grounded survived
    assert voice["bottom_line"] == "Bottom line — this splits the network."


# ── the load-bearing property: empty beats generic ────────────────────────────

def test_nothing_to_say_returns_empty_not_generic(monkeypatch):
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "1")
    # Model correctly returns empty asides for a thin report → they pass through empty.
    monkeypatch.setattr(
        provider, "get_llm_response",
        lambda *a, **k: '{"bottom_line": "Bottom line — this holds.", "aside": "", "contrarian_read": ""}',
    )
    voice = build_voice_sim(_sim_report())
    assert voice["aside"] == ""
    assert voice["contrarian_read"] == ""


def test_voice_layer_disabled_skips_llm(monkeypatch):
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "0")

    def _should_not_run(*a, **k):
        raise AssertionError("LLM must not be called when the voice layer is disabled")
    monkeypatch.setattr(provider, "get_llm_response", _should_not_run)

    voice = build_voice_sim(_sim_report())
    assert voice["bottom_line"].startswith("Bottom line —")   # deterministic fallback
    assert voice["human_metrics"] and voice["confidence_note"]
    assert voice["aside"] == "" and voice["contrarian_read"] == ""
