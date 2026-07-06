"""Tests for the post-panel council fact-check layer (cascade/council/fact_check.py).

Pure helpers (claim gathering, the summary tally/flag, status coercion) are
exercised directly. The two LLM stages are monkeypatched at
``cascade.llm.provider`` and the web search at ``cascade.llm.tools`` — no real
model, no network. The load-bearing properties:
  * a claim with no sources can never come back SUPPORTED;
  * a verdict-critical claim that isn't SUPPORTED raises the summary flag;
  * any failure (search raises, extraction empty, layer disabled) degrades to a
    safe block and never raises.
"""

import cascade.llm.provider as provider
import cascade.llm.tools as tools
from cascade.council.fact_check import (
    _coerce_status,
    _gather_claim_candidates,
    _summarize_claims,
    build_fact_check_council,
)


# ── fixtures ──────────────────────────────────────────────────────────────────

def _council_report(**over):
    rep = {
        "policy": "Waive all guild levies before the season",
        "roster_label": "Analytical Panel",
        "judgments": [
            {"judge_id": "law", "judge_name": "Legal Feasibility", "axis": "law",
             "verdict": "KILL", "score": 20,
             "key_risk": "The waiver is barred by Section 293 borrowing limits.",
             "fatal_flaws": ["Retrospective debt relief is outside charter authority."],
             "strengths": ["Popular with small guilds."]},
            {"judge_id": "fisc", "judge_name": "Fiscal & Delivery", "axis": "funding",
             "verdict": "REVISE", "score": 55,
             "key_risk": "The treasury deficit is already near the statutory ceiling.",
             "fatal_flaws": [], "strengths": []},
        ],
        "redline": [{"fix": "Cap the waiver at small guilds", "rationale": "The 2019 Northvale waiver overran its budget by 40%.", "raised_by": "Fiscal & Delivery"}],
        "strongest_dissent": "It rewards defaulters over honest members.",
        "consensus_verdict": "REVISE",
        "soundness_score": 45,
        "verdict_tally": {"APPROVE": 0, "REVISE": 1, "KILL": 1},
    }
    rep.update(over)
    return rep


def _plenary_report():
    return {
        "plenary": True,
        "policy": "Waive all guild levies before the season",
        "reports": [
            {"roster_label": "Domain Expert Bench", "judgments": [
                {"judge_name": "Bloc Arithmetic", "axis": "coalition", "verdict": "REVISE",
                 "score": 50, "key_risk": "The Wardens opposed the 2016 waiver.", "fatal_flaws": []}]},
            {"roster_label": "Red Team", "judgments": [
                {"judge_name": "Adversary", "axis": "attack", "verdict": "KILL", "score": 18,
                 "key_risk": "", "fatal_flaws": ["No appropriation bill has been tabled."]}]},
        ],
        "disagreement": "The benches split on legality.",
        "unified_redline": [{"fix": "Table an appropriation bill", "rationale": "Charter section 266 requires it.", "raised_by_bench": "Red Team"}],
    }


# ── pure: candidate gathering ─────────────────────────────────────────────────

def test_gather_candidates_single_excludes_strengths():
    cands = _gather_claim_candidates(_council_report())
    texts = [c["text"] for c in cands]
    # fatal_flaws + key_risk + dissent + redline rationale are mined…
    assert any("charter authority" in t for t in texts)
    assert any("Section 293" in t for t in texts)
    assert any("rewards defaulters" in t for t in texts)
    assert any("Northvale" in t for t in texts)
    # …strengths are not.
    assert not any("Popular with small guilds" in t for t in texts)


def test_gather_candidates_marks_verdict_critical():
    cands = _gather_claim_candidates(_council_report())
    by_text = {c["text"]: c for c in cands}
    # A fatal flaw is always verdict-critical.
    flaw = next(c for t, c in by_text.items() if "charter authority" in t)
    assert flaw["verdict_critical"] is True
    # key_risk is critical only for the KILL judge…
    kill_risk = next(c for t, c in by_text.items() if "Section 293" in t)
    assert kill_risk["verdict_critical"] is True
    # …and not for the REVISE judge.
    revise_risk = next(c for t, c in by_text.items() if "statutory ceiling" in t)
    assert revise_risk["verdict_critical"] is False


def test_gather_candidates_plenary_tags_bench():
    cands = _gather_claim_candidates(_plenary_report())
    texts = [c["text"] for c in cands]
    assert any("appropriation bill" in t for t in texts)
    assert any("Wardens opposed" in t for t in texts)
    assert any("split on legality" in t.lower() for t in texts)
    # bench name is threaded into raised_by
    bench_flaw = next(c for c in cands if "appropriation bill" in c["text"])
    assert "Red Team" in bench_flaw["raised_by"]


def test_gather_candidates_dedupes_and_caps():
    rep = _council_report(judgments=[
        {"judge_name": "A", "verdict": "KILL", "key_risk": "same risk", "fatal_flaws": ["same risk"]},
    ], redline=[], strongest_dissent="")
    cands = _gather_claim_candidates(rep)
    assert [c["text"] for c in cands] == ["same risk"]  # deduped by text


# ── pure: summary tally + flag ────────────────────────────────────────────────

def test_summarize_counts_and_headline():
    claims = [
        {"status": "SUPPORTED", "verdict_critical": True, "claim": "a"},
        {"status": "CONTESTED", "verdict_critical": False, "claim": "b"},
        {"status": "UNVERIFIABLE", "verdict_critical": False, "claim": "c"},
    ]
    s = _summarize_claims(claims)
    assert s["checked"] == 3 and s["supported"] == 1 and s["contested"] == 1 and s["unverifiable"] == 1
    assert "1 of 3" in s["headline"]
    assert s["flag"] == ""  # the only critical claim was SUPPORTED


def test_summarize_flags_unsupported_critical_claim():
    claims = [
        {"status": "UNVERIFIABLE", "verdict_critical": True, "claim": "The deficit is 3.5%", "raised_by": "Fiscal"},
        {"status": "SUPPORTED", "verdict_critical": False, "claim": "x"},
    ]
    s = _summarize_claims(claims)
    assert s["flag"]
    assert "verdict-critical" in s["flag"]
    assert "deficit" in s["flag"].lower()


def test_summarize_empty():
    s = _summarize_claims([])
    assert s["checked"] == 0 and s["flag"] == ""
    assert "No checkable factual claims" in s["headline"]


def test_coerce_status_defaults_unverifiable():
    assert _coerce_status("supported") == "SUPPORTED"
    assert _coerce_status("garbage") == "UNVERIFIABLE"
    assert _coerce_status(None) == "UNVERIFIABLE"


# ── stage mocking helpers ─────────────────────────────────────────────────────

def _fake_llm(extract_payload, adjudicate_payload):
    """A single get_llm_response stub that answers extraction vs adjudication by
    sniffing the prompt (the two stages use distinct, stable phrasings)."""
    def _inner(prompt, *a, **k):
        if "CHECKABLE FACTUAL CLAIMS" in prompt:
            return extract_payload
        return adjudicate_payload
    return _inner


def _one_claim_extract():
    return '[{"claim": "Section 293 caps treasury borrowing.", "query": "Section 293 borrowing limit", "source_index": 0}]'


# ── integration: labelling + sources ──────────────────────────────────────────

def test_build_labels_supported_with_sources(monkeypatch):
    monkeypatch.setenv("CASCADE_COUNCIL_FACT_CHECK", "1")
    monkeypatch.setattr(provider, "get_llm_response", _fake_llm(
        _one_claim_extract(),
        '[{"index": 0, "status": "SUPPORTED", "finding": "Section 293 does limit treasury borrowing."}]',
    ))
    monkeypatch.setattr(tools, "web_search", lambda q, max_results=3: [
        {"title": "Section 293 explained", "snippet": "Section 293 governs treasury borrowing.",
         "source": "lawnotes.example", "url": "https://lawnotes.example/x", "date": "2024-01-01"},
    ])

    fc = build_fact_check_council(_council_report())
    assert fc["status"] == "complete"
    assert len(fc["claims"]) == 1
    c = fc["claims"][0]
    assert c["status"] == "SUPPORTED"
    assert c["sources"] and c["sources"][0]["url"].startswith("https://")
    assert c["finding"]  # survived the grounding guard
    assert fc["summary"]["supported"] == 1
    assert "llm_usage" in fc and "summary" in fc["llm_usage"]


def test_no_sources_cannot_be_supported(monkeypatch):
    # The model wrongly claims SUPPORTED, but the web returned nothing → the
    # honesty backstop flips it to UNVERIFIABLE.
    monkeypatch.setenv("CASCADE_COUNCIL_FACT_CHECK", "1")
    monkeypatch.setattr(provider, "get_llm_response", _fake_llm(
        _one_claim_extract(),
        '[{"index": 0, "status": "SUPPORTED", "finding": "Confirmed."}]',
    ))
    monkeypatch.setattr(tools, "web_search", lambda q, max_results=3: [])

    fc = build_fact_check_council(_council_report())
    assert fc["claims"][0]["status"] == "UNVERIFIABLE"
    assert fc["claims"][0]["sources"] == []


def test_web_search_failure_degrades_to_unverifiable(monkeypatch):
    monkeypatch.setenv("CASCADE_COUNCIL_FACT_CHECK", "1")
    monkeypatch.setattr(provider, "get_llm_response", _fake_llm(
        _one_claim_extract(),
        '[{"index": 0, "status": "UNVERIFIABLE", "finding": ""}]',
    ))

    def _boom(*a, **k):
        raise RuntimeError("network down")
    monkeypatch.setattr(tools, "web_search", _boom)

    fc = build_fact_check_council(_council_report())  # must not raise
    assert fc["status"] == "complete"
    assert fc["claims"][0]["status"] == "UNVERIFIABLE"


def test_extraction_empty_skips(monkeypatch):
    monkeypatch.setenv("CASCADE_COUNCIL_FACT_CHECK", "1")
    monkeypatch.setattr(provider, "get_llm_response", _fake_llm("[]", "[]"))
    monkeypatch.setattr(tools, "web_search", lambda *a, **k: [])

    fc = build_fact_check_council(_council_report())
    assert fc["status"] == "skipped"
    assert fc["claims"] == []


def test_fabricated_finding_is_stripped(monkeypatch):
    # The adjudication finding names an entity present in neither the claim nor
    # the evidence → the grounding guard drops the sentence.
    monkeypatch.setenv("CASCADE_COUNCIL_FACT_CHECK", "1")
    monkeypatch.setattr(provider, "get_llm_response", _fake_llm(
        _one_claim_extract(),
        '[{"index": 0, "status": "CONTESTED", "finding": "Ravi Sharma disputed this in 2021."}]',
    ))
    monkeypatch.setattr(tools, "web_search", lambda q, max_results=3: [
        {"title": "Borrowing note", "snippet": "Treasuries may borrow within limits.",
         "source": "budgetwatch.example", "url": "https://budgetwatch.example/y", "date": ""},
    ])

    fc = build_fact_check_council(_council_report())
    assert "Sharma" not in fc["claims"][0]["finding"]
    assert fc["claims"][0]["finding"] == ""  # nothing grounded survived


def test_disabled_skips_and_calls_no_llm(monkeypatch):
    monkeypatch.setenv("CASCADE_COUNCIL_FACT_CHECK", "0")

    def _should_not_run(*a, **k):
        raise AssertionError("LLM must not be called when fact-check is disabled")
    monkeypatch.setattr(provider, "get_llm_response", _should_not_run)
    monkeypatch.setattr(tools, "web_search", _should_not_run)

    fc = build_fact_check_council(_council_report())
    assert fc["status"] == "skipped"
    assert fc["claims"] == []
