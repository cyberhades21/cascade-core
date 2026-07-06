"""Tests for the Council pure logic (cascade/council/council.py).

No LLM, no engine, no store — exercises the board maths and the deterministic
chairman fallback over synthetic judgments. (Roster loading is covered in
test_agent_prompt.py against the synthetic vertical's judges file.)
"""

from cascade.council.council import (
    PLENARY_ID,
    _merge_summaries,
    aggregate_council,
    aggregate_plenary,
    confidence_band,
    consensus_verdict,
    normalise_mode,
    score_dispersion,
    verdict_tally,
)


# ── pure board maths ──────────────────────────────────────────────────────────

def test_consensus_verdict_modal():
    assert consensus_verdict(["APPROVE", "APPROVE", "REVISE"]) == "APPROVE"
    assert consensus_verdict(["KILL", "KILL", "REVISE"]) == "KILL"


def test_consensus_verdict_ties_break_cautious():
    # APPROVE vs REVISE tie → the more cautious REVISE.
    assert consensus_verdict(["APPROVE", "REVISE"]) == "REVISE"
    # REVISE vs KILL tie → KILL.
    assert consensus_verdict(["REVISE", "KILL"]) == "KILL"
    # Three-way tie → most cautious (KILL).
    assert consensus_verdict(["APPROVE", "REVISE", "KILL"]) == "KILL"


def test_consensus_verdict_empty_defaults_revise():
    assert consensus_verdict([]) == "REVISE"


def test_score_dispersion_and_confidence():
    assert score_dispersion([50.0]) == 0.0           # single judge → 0
    assert score_dispersion([50, 50, 50]) == 0.0     # unanimous → 0
    assert score_dispersion([20, 80]) > 20           # wide spread
    assert confidence_band(0.0) == "HIGH"
    assert confidence_band(15.0) == "MEDIUM"
    assert confidence_band(30.0) == "LOW"


def test_verdict_tally_counts_and_coerces():
    t = verdict_tally(["APPROVE", "kill", "REVISE", "garbage"])
    assert t == {"APPROVE": 1, "REVISE": 2, "KILL": 1}  # garbage coerces to REVISE


def test_normalise_mode():
    assert normalise_mode("quick") == "QUICK"
    assert normalise_mode("RIGOROUS") == "RIGOROUS"
    assert normalise_mode(None) == "RIGOROUS"
    assert normalise_mode("nonsense") == "RIGOROUS"


# ── aggregation ───────────────────────────────────────────────────────────────

def _judgments():
    return [
        {"judge_id": "a", "judge_name": "A", "axis": "ax-a", "verdict": "KILL", "score": 20,
         "key_risk": "legally void", "fix": "drop the retrospective clause", "fatal_flaws": ["outside charter authority"]},
        {"judge_id": "b", "judge_name": "B", "axis": "ax-b", "verdict": "REVISE", "score": 55,
         "key_risk": "funding unclear", "fix": "name the funding source", "fatal_flaws": []},
        {"judge_id": "c", "judge_name": "C", "axis": "ax-c", "verdict": "REVISE", "score": 60,
         "key_risk": "optics risk", "fix": "pre-brief allies", "fatal_flaws": []},
    ]


def test_aggregate_with_chairman():
    chairman = {
        "consensus_verdict": "REVISE", "soundness_score": 48,
        "headline": "Fixable but legally exposed.",
        "strongest_dissent": "It may be struck down as outside charter authority.",
        "redline": [{"fix": "drop the retrospective clause", "rationale": "charter authority", "raised_by": "A"}],
    }
    rep = aggregate_council("Policy X", _judgments(), chairman,
                            roster_id="analytical", roster_label="Standing Analytical Panel", mode="RIGOROUS")
    assert rep["consensus_verdict"] == "REVISE"
    assert rep["soundness_score"] == 48
    assert rep["synthesis_mode"] == "chairman"
    assert rep["verdict_tally"] == {"APPROVE": 0, "REVISE": 2, "KILL": 1}
    assert rep["panel_verdict"] == "REVISE"
    assert rep["roster_id"] == "analytical"
    assert rep["score_dispersion"] > 0
    assert rep["redline"]


def test_aggregate_falls_back_without_chairman():
    rep = aggregate_council("Policy X", _judgments(), None)
    assert rep["synthesis_mode"] == "deterministic_fallback"
    # Modal verdict is REVISE (2 of 3); fallback uses it.
    assert rep["consensus_verdict"] == "REVISE"
    # Redline is built from per-judge fixes, worst-rated judge first.
    assert rep["redline"][0]["fix"] == "drop the retrospective clause"
    assert rep["redline"][0]["raised_by"] == "A"
    # Strongest dissent surfaces the harshest judge's key risk.
    assert "legally void" in rep["strongest_dissent"]
    # Mean of 20/55/60 = 45.0
    assert rep["mean_score"] == 45.0


def test_aggregate_clamps_bad_scores():
    judgments = [
        {"judge_id": "a", "judge_name": "A", "verdict": "APPROVE", "score": 999, "fix": "f"},
        {"judge_id": "b", "judge_name": "B", "verdict": "APPROVE", "score": "oops", "fix": "g"},
    ]
    rep = aggregate_council("P", judgments, None)
    # 999 clamps to 100, "oops" coerces to default 50 → mean 75.
    assert rep["mean_score"] == 75.0
    assert rep["consensus_verdict"] == "APPROVE"


# ── plenary (Full Bench) aggregation ──────────────────────────────────────────

def _roster_report(roster_id, label, verdict, score, redline_fix="fix it"):
    return {
        "roster_id": roster_id, "roster_label": label,
        "consensus_verdict": verdict, "soundness_score": score, "confidence": "HIGH",
        "panel_size": 7, "strongest_dissent": f"{label} dissent",
        "redline": [{"fix": redline_fix, "rationale": "r", "raised_by": "x"}],
        "judgments": [],
    }


def test_plenary_unanimous_high_confidence():
    reports = [
        _roster_report("domain_bench", "Domain Expert Bench", "APPROVE", 80),
        _roster_report("analytical", "Standing Analytical Panel", "APPROVE", 78),
        _roster_report("red_team", "Generic Red Team", "APPROVE", 82),
    ]
    p = aggregate_plenary("Policy", reports, None)
    assert p["plenary"] is True
    assert p["agreement_label"] == "UNANIMOUS"
    assert p["meta_verdict"] == "APPROVE"
    assert p["confidence"] == "HIGH"
    assert p["combined_soundness"] == 80.0
    assert p["roster_id"] == PLENARY_ID
    assert p["panel_size"] == 21
    # Aliases let downstream code treat it like any council report.
    assert p["consensus_verdict"] == "APPROVE" and p["soundness_score"] == 80.0


def test_plenary_divided_is_low_confidence_and_cautious():
    reports = [
        _roster_report("domain_bench", "Domain Expert Bench", "APPROVE", 75),
        _roster_report("analytical", "Standing Analytical Panel", "REVISE", 50),
        _roster_report("red_team", "Generic Red Team", "KILL", 20),
    ]
    p = aggregate_plenary("Policy", reports, None)
    assert p["agreement_label"] == "DIVIDED"
    assert p["confidence"] == "LOW"
    # Three-way split → most cautious verdict (KILL).
    assert p["meta_verdict"] == "KILL"
    assert p["disagreement"]  # populated when not unanimous
    # Unified redline merges each bench's fixes (most-cautious bench first).
    assert p["unified_redline"]


def test_plenary_respects_meta_block():
    reports = [
        _roster_report("domain_bench", "Domain Expert Bench", "REVISE", 55),
        _roster_report("analytical", "Standing Analytical Panel", "REVISE", 60),
        _roster_report("red_team", "Generic Red Team", "APPROVE", 70),
    ]
    meta = {"meta_verdict": "REVISE", "combined_soundness": 58,
            "headline": "Fixable.", "agreement": "all see promise",
            "disagreement": "red team more bullish",
            "unified_redline": [{"fix": "tighten scope", "rationale": "r", "raised_by_bench": "Domain Expert Bench"}]}
    p = aggregate_plenary("Policy", reports, meta)
    assert p["meta_verdict"] == "REVISE"
    assert p["combined_soundness"] == 58
    assert p["synthesis_mode"] == "meta_chairman"
    assert p["agreement_label"] == "SPLIT"  # 2 distinct verdicts


# ── token tracker: merging usage summaries ─────────────────────────────────────

def _summary(calls, prompt, completion, cost, *, provider="anthropic", model="m", phase="p"):
    total = prompt + completion
    row = {"calls": calls, "prompt_tokens": prompt, "completion_tokens": completion,
           "total_tokens": total, "cost_usd": cost, "latency_ms": 100 * calls}
    return {
        "calls": calls, "successful_calls": calls, "failed_calls": 0,
        "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total,
        "cost_usd": cost, "total_latency_ms": 100 * calls, "avg_latency_ms": 100,
        "by_provider": {provider: dict(row)},
        "by_model": {model: dict(row)},
        "by_phase": {phase: dict(row)},
    }


def test_merge_summaries_sums_top_line_and_buckets():
    # Panel + voice + fact-check: disjoint scopes folded into the run's grand total.
    merged = _merge_summaries([
        _summary(8, 1000, 400, 0.01, model="opus", phase="council_judge"),
        _summary(1, 200, 80, 0.002, model="haiku", phase="council_voice"),
        _summary(2, 500, 150, 0.004, model="haiku", phase="council_fact_check"),
    ])
    assert merged["calls"] == 11
    assert merged["prompt_tokens"] == 1700
    assert merged["completion_tokens"] == 630
    assert merged["total_tokens"] == 2330
    assert merged["cost_usd"] == 0.016
    # Buckets are preserved and summed by key (haiku appears in two scopes).
    assert set(merged["by_model"]) == {"opus", "haiku"}
    assert merged["by_model"]["haiku"]["calls"] == 3
    assert merged["by_model"]["haiku"]["total_tokens"] == 930
    assert set(merged["by_phase"]) == {"council_judge", "council_voice", "council_fact_check"}


def test_merge_summaries_skips_empty():
    # A disabled layer contributes an empty/falsy summary — merge must ignore it.
    merged = _merge_summaries([_summary(3, 300, 100, 0.005), {}, None])
    assert merged["calls"] == 3
    assert merged["total_tokens"] == 400
    assert merged["by_provider"]["anthropic"]["calls"] == 3
