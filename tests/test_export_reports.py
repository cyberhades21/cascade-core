"""
HTML-render tests for the Vulnerability Scan + War Room PDF reports.

Renders the Jinja templates directly (no WeasyPrint / GTK3 needed) and asserts the
key content lands. The PDF byte conversion is a thin WeasyPrint wrapper exercised
separately via the endpoint contract tests.
"""

from __future__ import annotations

import pytest

from cascade.api.export import render_vulnerability_html, render_war_room_html

_VULN_REPORT = {
    "subject_id": "leader_north", "subject_name": "Chairwoman Vega", "n_attacks": 2,
    "max_exposure": 78.0, "mean_exposure": 60.0,
    "top_vulnerability": {
        "attack": "Rivals hammer the chair over the levy shortfall", "angle": "levy shortfall",
        "issuing_entity": "Southern Assembly", "exposure_score": 78.0, "hostile_tense_pct": 55.0,
        "severe_fault_lines": 3, "critical_segments": ["Northern Reach"], "cross_pressured": [],
        "top_fault_line": "Levy anger",
    },
    "vulnerabilities": [
        {
            "attack": "Rivals hammer the chair over the levy shortfall", "angle": "levy shortfall",
            "issuing_entity": "Southern Assembly", "exposure_score": 78.0, "hostile_tense_pct": 55.0,
            "severe_fault_lines": 3, "critical_segments": ["Northern Reach"], "cross_pressured": [],
            "top_fault_line": "Levy anger",
        },
        {
            "attack": "Grain-quota grievance campaign", "angle": "quotas",
            "issuing_entity": "OPPOSITION", "exposure_score": 42.0, "hostile_tense_pct": 30.0,
            "severe_fault_lines": 1, "critical_segments": [], "cross_pressured": [],
            "top_fault_line": None,
        },
    ],
    "cracking_segments": ["Northern Reach", "Harbor Ward"],
    "note": "Adversarial pre-mortem note.",
}

_WAR_BOARD = {
    "player_id": "leader_north", "player_name": "Chairwoman Vega", "opening_move": "Free transit fare pledge",
    "rounds_requested": 3, "rounds_played": 2,
    "turns": [
        {
            "turn": 0, "actor_id": "leader_north", "actor_name": "Chairwoman Vega", "side": "PLAYER",
            "move": "Free transit fare pledge", "your_counter": "", "sim_id": "SIM-1", "status": "complete",
            "reception": 20.0, "momentum": 20.0, "verdict": "HOLDS", "level": "LOW",
            "net_sentiment": 0.3, "supportive_pct": 50, "hostile_tense_pct": 20,
            "severe_fault_lines": 1, "top_fault_line": "Urban anger",
            "fault_lines": [{"title": "Urban anger", "severity": "HIGH"}],
            "aggregate_sentiment": {"supportive_percent": 50, "tense_percent": 10, "hostile_percent": 10, "passive_percent": 30},
            "next_pick": {"opponent_id": "leader_south", "opponent_name": "Consul Marr", "move": "Counter-rally in the south", "likelihood": "HIGH", "score": 2.5},
            "alternatives": [{"opponent_name": "Guild Observer", "move": "Guild audit demand", "score": 1.2}],
        },
        {
            "turn": 1, "actor_id": "leader_south", "actor_name": "Consul Marr", "side": "OPPONENT",
            "move": "Counter-rally in the south", "your_counter": "Announce a concrete concession",
            "sim_id": "SIM-2", "status": "complete", "reception": 30.0, "momentum": -10.0,
            "verdict": "SPLITS THE NETWORK", "level": "HIGH", "net_sentiment": -0.2,
            "supportive_pct": 20, "hostile_tense_pct": 50, "severe_fault_lines": 2, "top_fault_line": "y",
            "fault_lines": [], "aggregate_sentiment": {"supportive_percent": 20, "tense_percent": 25, "hostile_percent": 25, "passive_percent": 30},
            "next_pick": None, "alternatives": [],
        },
    ],
    "momentum_trajectory": [20.0, -10.0],
    "final_momentum": -10.0,
    "board_verdict": {"label": "CONTESTED EXCHANGE", "level": "ELEVATED", "momentum": -10.0},
    "decisive_turn": 1,
    "note": "Adversarial exchange note.",
}


def test_render_vulnerability_full():
    html = render_vulnerability_html(_VULN_REPORT, "full", scan_id="SCAN-X", generated="2026-07-07T00:00:00Z")
    assert "EXPOSURE REPORT" in html
    assert "Chairwoman Vega" in html
    assert "Rivals hammer the chair over the levy shortfall" in html
    assert "Grain-quota grievance campaign" in html      # full report lists every vulnerability
    assert "Harbor Ward" in html                          # cross-cutting cracking segments
    assert "78" in html


def test_render_vulnerability_brief():
    html = render_vulnerability_html(_VULN_REPORT, "brief", scan_id="SCAN-X")
    assert "EXPOSURE BRIEF" in html
    assert "Rivals hammer the chair over the levy shortfall" in html   # top vuln shown
    assert "Grain-quota grievance campaign" not in html                # brief omits the rest


def test_render_war_room_full():
    html = render_war_room_html(_WAR_BOARD, "full", room_id="WAR-X", generated="2026-07-07T00:00:00Z")
    assert "WAR BOARD" in html
    assert "Free transit fare pledge" in html
    assert "Counter-rally in the south" in html
    assert "Announce a concrete concession" in html    # your_counter pre-empt
    assert "Guild audit demand" in html                 # roads-not-taken
    assert "CONTESTED EXCHANGE" in html


def test_render_war_room_brief():
    html = render_war_room_html(_WAR_BOARD, "brief", room_id="WAR-X")
    assert "WAR BOARD BRIEF" in html
    assert "Free transit fare pledge" in html
    assert "CONTESTED EXCHANGE" in html
    assert "Decisive blow" in html
    assert "Guild audit demand" not in html             # brief omits per-turn branch detail


def test_render_unknown_flavor_raises():
    with pytest.raises(ValueError):
        render_vulnerability_html(_VULN_REPORT, "nope")
    with pytest.raises(ValueError):
        render_war_room_html(_WAR_BOARD, "nope")
