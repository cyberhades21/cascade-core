"""Regression tests for the /api/dev/evaluate-agent response contract.

Deterministic agents (aggregate roll-ups) and caught-fallback paths make no
recorded LLM call, so the handler returns no usage. The response model must
accept that — otherwise FastAPI raises ResponseValidationError and the
endpoint 500s."""

from __future__ import annotations

from cascade.api.schemas import DevEvaluateResponse

_BASE = {
    "agent": {"id": "group_miners", "name": "Miners Guild", "type": "group", "tier": 2.0},
    "prompt": "…",
    "reaction": {},
}


def test_response_validates_with_no_llm_usage():
    """The empty-usage case (the original 500) must validate to None."""
    resp = DevEvaluateResponse(**_BASE, llm_usage=None)
    assert resp.llm_usage is None


def test_response_validates_with_llm_usage_omitted():
    """Field is optional and defaults to None."""
    resp = DevEvaluateResponse(**_BASE)
    assert resp.llm_usage is None


def test_response_still_carries_populated_usage():
    """A real LLM call still round-trips through the model."""
    usage = {
        "provider": "anthropic",
        "model": "claude-sonnet-4-6",
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "latency_ms": 800,
        "cost_usd": 0.001,
    }
    resp = DevEvaluateResponse(**_BASE, llm_usage=usage)
    assert resp.llm_usage is not None
    assert resp.llm_usage.provider == "anthropic"
    assert resp.llm_usage.total_tokens == 15


def test_dev_evaluate_endpoint_mock(client):
    """End-to-end single-agent evaluation with the mock provider."""
    r = client.post("/api/dev/evaluate-agent", json={
        "agent_id": "group_miners",
        "scenario_directive": "The Northern Council raises the guild levy.",
        "issuing_entity": "Northern Council",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["agent"]["id"] == "group_miners"
    assert "--- STIMULUS ---" in body["prompt"]
    assert body["reaction"]["agent_id"] == "group_miners"
