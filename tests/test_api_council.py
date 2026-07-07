"""
Contract tests for the Council endpoints. ``run_council`` is monkeypatched so the
background thread returns a canned verdict report instantly — no LLM, no tokens.

The council worker imports run_council/run_plenary/build_fact_check_council
inside the job function, so patching the source modules' attributes reaches it.
"""

from __future__ import annotations

import time


def _canned_report():
    return {
        "policy": "Free transit up to 200 rides",
        "roster_id": "analytical",
        "roster_label": "Standing Analytical Panel",
        "mode": "RIGOROUS",
        "panel_size": 7,
        "judgments": [{"judge_id": "lens_fiscal", "judge_name": "Fiscal & Delivery",
                       "verdict": "REVISE", "score": 40, "axis": "funding"}],
        "mean_score": 52.0,
        "soundness_score": 50,
        "score_dispersion": 12.0,
        "confidence": "MEDIUM",
        "verdict_tally": {"APPROVE": 2, "REVISE": 4, "KILL": 1},
        "panel_verdict": "REVISE",
        "consensus_verdict": "REVISE",
        "headline": "Fixable but unfunded.",
        "strongest_dissent": "No funding source named.",
        "redline": [{"fix": "name the funding source", "rationale": "fiscal gap", "raised_by": "Fiscal & Delivery"}],
    }


def _poll(client, council_id, tries=60):
    s = {}
    for _ in range(tries):  # poll the daemon thread to completion (bounded)
        s = client.get(f"/api/council/{council_id}").json()
        if s["status"] in ("complete", "error"):
            break
        time.sleep(0.05)
    return s


def test_council_lifecycle(client, monkeypatch):
    import cascade.council.council as council_mod
    monkeypatch.setattr(council_mod, "run_council", lambda *a, **k: _canned_report())
    # The worker attaches a grounded voice block + a web fact-check; keep this
    # contract LLM-free and offline (both have their own tests).
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "0")
    monkeypatch.setenv("CASCADE_COUNCIL_FACT_CHECK", "0")

    r = client.post("/api/council", json={
        "policy": "Free transit up to 200 rides", "roster_id": "analytical", "mode": "RIGOROUS",
    })
    assert r.status_code == 202
    body = r.json()
    council_id = body["council_id"]
    assert council_id.startswith("COUNCIL-") and body["status"] == "queued"

    s = _poll(client, council_id)
    assert s["status"] == "complete"
    assert s["report"]["consensus_verdict"] == "REVISE"
    assert s["report"]["council_id"] == council_id  # service id is authoritative
    assert s["roster_id"] == "analytical"


def test_council_lifecycle_attaches_fact_check(client, monkeypatch):
    """When enabled, the worker attaches the fact-check block to the report. The
    layer itself is monkeypatched (it has its own offline tests) so this stays a
    contract test for the wiring."""
    import cascade.council.council as council_mod
    import cascade.council.fact_check as fc_mod
    monkeypatch.setattr(council_mod, "run_council", lambda *a, **k: _canned_report())
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "0")
    monkeypatch.setenv("CASCADE_COUNCIL_FACT_CHECK", "1")
    canned_fc = {
        "status": "complete",
        "claims": [{"claim": "No funding source named.", "raised_by": "Fiscal & Delivery",
                    "verdict_critical": True, "status": "UNVERIFIABLE", "finding": "", "sources": []}],
        "summary": {"checked": 1, "supported": 0, "contested": 0, "unverifiable": 1,
                    "headline": "0 of 1 load-bearing claims corroborated, 1 unverifiable.",
                    "flag": "1 verdict-critical claim could not be corroborated."},
    }
    monkeypatch.setattr(fc_mod, "build_fact_check_council", lambda report: canned_fc)

    r = client.post("/api/council", json={
        "policy": "Free transit up to 200 rides", "roster_id": "analytical", "mode": "RIGOROUS",
    })
    council_id = r.json()["council_id"]

    s = _poll(client, council_id)
    assert s["status"] == "complete"
    assert s["report"]["fact_check"]["status"] == "complete"
    assert s["report"]["fact_check"]["summary"]["flag"]


def test_council_rosters_endpoint(client):
    r = client.get("/api/council/rosters")
    assert r.status_code == 200
    ids = {x["id"] for x in r.json()["rosters"]}
    # The synthetic vertical's rosters plus the synthetic Full Bench (plenary) entry.
    assert {"analytical", "red_team", "__plenary__"} <= ids


def _canned_plenary():
    return {
        "plenary": True,
        "policy": "Free transit up to 200 rides",
        "roster_id": "__plenary__",
        "roster_label": "Full Bench",
        "mode": "RIGOROUS",
        "panel_size": 21,
        "meta_verdict": "REVISE",
        "combined_soundness": 52,
        "agreement_label": "SPLIT",
        "score_dispersion": 14.0,
        "confidence": "MEDIUM",
        "verdict_tally": {"APPROVE": 1, "REVISE": 2, "KILL": 0},
        "roster_breakdown": [],
        "consensus_verdict": "REVISE",
        "soundness_score": 52,
        "headline": "Benches split; fixable.",
        "disagreement": "Red team more bullish than the analytical bench.",
        "unified_redline": [],
        "reports": [],
    }


def test_plenary_lifecycle(client, monkeypatch):
    import cascade.council.council as council_mod
    monkeypatch.setattr(council_mod, "run_plenary", lambda *a, **k: _canned_plenary())
    # Keep the worker LLM-free for this lifecycle contract (see test_council_lifecycle).
    monkeypatch.setenv("CASCADE_VOICE_LAYER", "0")
    monkeypatch.setenv("CASCADE_COUNCIL_FACT_CHECK", "0")

    r = client.post("/api/council", json={
        "policy": "Free transit up to 200 rides", "roster_id": "__plenary__", "mode": "RIGOROUS",
    })
    assert r.status_code == 202
    council_id = r.json()["council_id"]

    s = _poll(client, council_id)
    assert s["status"] == "complete"
    assert s["report"]["plenary"] is True
    assert s["report"]["meta_verdict"] == "REVISE"
    assert s["roster_id"] == "__plenary__"


def test_council_404(client):
    assert client.get("/api/council/COUNCIL-NOPE").status_code == 404


def test_council_requires_policy(client):
    r = client.post("/api/council", json={"policy": "  ", "roster_id": "analytical"})
    assert r.status_code == 400


def test_council_rejects_unknown_roster(client):
    r = client.post("/api/council", json={"policy": "x", "roster_id": "not_a_roster"})
    assert r.status_code == 400


def test_council_rejects_bad_mode(client):
    r = client.post("/api/council", json={"policy": "x", "roster_id": "analytical", "mode": "TURBO"})
    assert r.status_code == 400


def test_council_export_404(client):
    assert client.get("/api/council/COUNCIL-NOPE/export.pdf").status_code == 404


def test_council_export_not_complete(client):
    from cascade.api.services import council_service
    council_service.councils["COUNCIL-PENDING"] = {"roster_id": "analytical", "status": "running", "report": None}
    try:
        assert client.get("/api/council/COUNCIL-PENDING/export.pdf").status_code == 409
    finally:
        council_service.councils.pop("COUNCIL-PENDING", None)


def test_council_export_bad_flavor(client):
    from cascade.api.services import council_service
    council_service.councils["COUNCIL-DONE"] = {"roster_id": "analytical", "status": "complete", "report": _canned_report()}
    try:
        r = client.get("/api/council/COUNCIL-DONE/export.pdf?flavor=nope")
        assert r.status_code == 400
    finally:
        council_service.councils.pop("COUNCIL-DONE", None)


def test_council_export_streams_pdf(client, monkeypatch):
    from cascade.api.services import council_service
    import cascade.api.export as export
    monkeypatch.setattr(export, "render_council_pdf", lambda *a, **k: b"%PDF-1.4 fake")
    council_service.councils["COUNCIL-PDF"] = {"roster_id": "analytical", "status": "complete", "report": _canned_report()}
    try:
        r = client.get("/api/council/COUNCIL-PDF/export.pdf?flavor=full")
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"
        assert r.content.startswith(b"%PDF")
    finally:
        council_service.councils.pop("COUNCIL-PDF", None)
