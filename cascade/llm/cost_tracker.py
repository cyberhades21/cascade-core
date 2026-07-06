"""Per-simulation LLM cost + token tracker.

The tracker is scoped via a contextvar so concurrent simulations stay isolated.
Each provider wrapper calls `record(...)` after a successful LLM round-trip;
the engine wraps `run_simulation` in `track_usage()` and attaches the resulting
log/summary to the final report and to live SSE events.

Prices are best-effort USD/1M tokens. Local providers (Ollama) and the mock
provider report tokens but cost is 0. Update PRICES when switching to a newer
model tier.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Generator


# USD per 1,000,000 tokens. (input, output)
# Keep keys lowercase; lookup is by exact match first, then substring fallback.
PRICES: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-opus-4-7":              (15.00, 75.00),
    "claude-opus-4-6":              (15.00, 75.00),
    "claude-sonnet-4-6":            (3.00, 15.00),
    "claude-sonnet-4-5":            (3.00, 15.00),
    "claude-haiku-4-5":             (1.00, 5.00),
    "claude-haiku-4-5-20251001":    (1.00, 5.00),
    "claude-3-5-sonnet":            (3.00, 15.00),
    "claude-3-5-haiku":             (0.80, 4.00),
    "claude-3-opus":                (15.00, 75.00),

    # OpenAI
    "gpt-4o":                       (2.50, 10.00),
    "gpt-4o-mini":                  (0.15, 0.60),
    "gpt-4-turbo":                  (10.00, 30.00),
    "gpt-4":                        (30.00, 60.00),
    "gpt-3.5-turbo":                (0.50, 1.50),
    "o1":                           (15.00, 60.00),
    "o1-mini":                      (3.00, 12.00),

    # Google
    "gemini-1.5-pro":               (1.25, 5.00),
    "gemini-1.5-flash":             (0.075, 0.30),
    "gemini-2.0-flash":             (0.10, 0.40),

    # Ollama / local / mock — tokens are real, cost is zero.
    # Any model used through those providers falls back to (0, 0).
}

_FREE_PROVIDERS = {"ollama", "mock"}


_current_usage: ContextVar[list[dict] | None] = ContextVar("cascade_llm_usage", default=None)
_on_record_cb: ContextVar = ContextVar("cascade_llm_on_record", default=None)


def _price_for(model: str, provider: str) -> tuple[float, float]:
    """Return (input_usd_per_1m, output_usd_per_1m) for a model. Local → free."""
    if provider in _FREE_PROVIDERS:
        return (0.0, 0.0)
    if not model:
        return (0.0, 0.0)
    key = model.lower()
    if key in PRICES:
        return PRICES[key]
    # Substring fallback (handles dated suffixes / new variants gracefully).
    for known, price in PRICES.items():
        if known in key or key in known:
            return price
    return (0.0, 0.0)


def estimate_cost_usd(provider: str, model: str, prompt_tokens: int, completion_tokens: int) -> float:
    p_in, p_out = _price_for(model, provider)
    return round(prompt_tokens * p_in / 1_000_000 + completion_tokens * p_out / 1_000_000, 6)


@contextmanager
def track_usage(on_record=None) -> Generator[list[dict], None, None]:
    """Scope LLM call recording to a block. Concurrent sims stay isolated.

    `on_record(entry, running_summary)` is invoked once per recorded call. The
    engine uses this to emit live `llm_usage` SSE events without polling.
    """
    log: list[dict] = []
    token = _current_usage.set(log)
    cb_token = _on_record_cb.set(on_record)
    try:
        yield log
    finally:
        _current_usage.reset(token)
        _on_record_cb.reset(cb_token)


def is_tracking() -> bool:
    return _current_usage.get() is not None


def record(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: int,
    *,
    phase: str | None = None,
    agent_id: str | None = None,
    error: str | None = None,
) -> dict:
    """Append a single LLM-call record to the active simulation's usage log.

    Returns the call record so callers can also emit it as a live event.
    Safe to call when no `track_usage()` scope is active (no-op).
    """
    total = (prompt_tokens or 0) + (completion_tokens or 0)
    cost = estimate_cost_usd(provider, model, prompt_tokens or 0, completion_tokens or 0)
    entry = {
        "provider": provider,
        "model": model,
        "prompt_tokens": int(prompt_tokens or 0),
        "completion_tokens": int(completion_tokens or 0),
        "total_tokens": int(total),
        "cost_usd": cost,
        "latency_ms": int(latency_ms or 0),
        "phase": phase or "evaluate",
        "agent_id": agent_id,
        "error": error,
    }
    log = _current_usage.get()
    if log is not None:
        log.append(entry)
        cb = _on_record_cb.get()
        if cb is not None:
            try:
                cb(entry, summarise(log))
            except Exception:
                pass
    return entry


# ── Annotation helpers (used by the engine to tag the *next* call) ────────────
# The provider wrapper records {phase, agent_id} from these contextvars so the
# engine doesn't need to plumb extra args through `get_llm_response`.

_current_phase: ContextVar[str] = ContextVar("cascade_llm_phase", default="evaluate")
_current_agent: ContextVar[str | None] = ContextVar("cascade_llm_agent", default=None)


@contextmanager
def annotate(phase: str = "evaluate", agent_id: str | None = None) -> Generator[None, None, None]:
    p_tok = _current_phase.set(phase)
    a_tok = _current_agent.set(agent_id)
    try:
        yield
    finally:
        _current_phase.reset(p_tok)
        _current_agent.reset(a_tok)


def current_annotation() -> tuple[str, str | None]:
    return _current_phase.get(), _current_agent.get()


# ── Summary builder ───────────────────────────────────────────────────────────

def summarise(log: list[dict]) -> dict:
    """Build the aggregate stats block attached to the simulation report.

    The shape is consumed by API clients (live preview + results page) and by
    SSE `llm_usage` events. Keep keys stable.
    """
    n = len(log)
    successful = [e for e in log if not e.get("error")]
    failed = n - len(successful)

    total_prompt = sum(e["prompt_tokens"] for e in successful)
    total_completion = sum(e["completion_tokens"] for e in successful)
    total_cost = round(sum(e["cost_usd"] for e in successful), 6)
    total_latency_ms = sum(e["latency_ms"] for e in successful)

    by_provider: dict[str, dict] = {}
    by_model: dict[str, dict] = {}
    by_phase: dict[str, dict] = {}

    def _bump(bucket: dict, key: str, e: dict) -> None:
        row = bucket.setdefault(key, {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
            "total_tokens": 0, "cost_usd": 0.0, "latency_ms": 0,
        })
        row["calls"] += 1
        row["prompt_tokens"] += e["prompt_tokens"]
        row["completion_tokens"] += e["completion_tokens"]
        row["total_tokens"] += e["total_tokens"]
        row["cost_usd"] = round(row["cost_usd"] + e["cost_usd"], 6)
        row["latency_ms"] += e["latency_ms"]

    for e in successful:
        _bump(by_provider, e.get("provider") or "unknown", e)
        _bump(by_model,    e.get("model")    or "unknown", e)
        _bump(by_phase,    e.get("phase")    or "evaluate", e)

    avg_latency = int(total_latency_ms / len(successful)) if successful else 0

    return {
        "calls": n,
        "successful_calls": len(successful),
        "failed_calls": failed,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
        "cost_usd": total_cost,
        "total_latency_ms": total_latency_ms,
        "avg_latency_ms": avg_latency,
        "by_provider": by_provider,
        "by_model": by_model,
        "by_phase": by_phase,
    }
