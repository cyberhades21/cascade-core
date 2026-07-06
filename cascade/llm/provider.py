"""LLM provider abstraction.

Select backend via CASCADE_LLM_PROVIDER env var:
    ollama | anthropic | openai | google | mock

"mock" is a deterministic offline backend for tests and smoke runs: it returns
a syntactically valid agent-reaction JSON derived from a hash of the prompt,
so full simulations can run with zero network access or API keys.

Every successful call records {provider, model, prompt_tokens, completion_tokens,
cost_usd, latency_ms, phase, agent_id} via cost_tracker.record(...). The engine
wraps each simulation in `cost_tracker.track_usage()` to scope the accumulator.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

from dotenv import load_dotenv

from .cost_tracker import current_annotation, record

load_dotenv()

# Module-level Anthropic client — reused across calls to avoid rebuilding the
# HTTP connection pool on every agent evaluation. Thread-safe per Anthropic SDK docs.
_anthropic_client = None


def _get_anthropic_client(api_key: str):
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic  # type: ignore
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
    return _anthropic_client


_REPRO_SEED = int(os.getenv("CASCADE_REPRO_SEED", "42"))


def get_llm_response(
    prompt: str,
    system: str = "",
    temperature: float | None = None,
    provider: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
) -> str:
    """Get an LLM completion.

    `provider` overrides CASCADE_LLM_PROVIDER for this call — used for per-tier
    routing (e.g. force Anthropic for high-stakes tier-1 agents even when the
    default provider is Ollama).

    `model` overrides the per-provider model env var (ANTHROPIC_MODEL,
    OPENAI_MODEL, etc.) for this call only. None = use the env default.

    `temperature` is optional — when None, each provider uses its default.
    Pass `temperature=0.0` for deterministic retries on parse-failure, or
    higher values to fight templated responses.

    `max_tokens` overrides the per-provider output-token cap for this call only.
    None = provider default (2048 Anthropic / 1024 OpenAI). Report-synthesis
    calls that legitimately need long output should pass a higher value —
    defaults get silently truncated mid-JSON on large simulations.

    When CASCADE_REPRO=1 is set, temperature is forced to 0.0 regardless of the
    caller's value. Note: hosted-API temp-0 is not bit-deterministic; use n≥3
    runs per arm for A/B comparisons.
    """
    if os.getenv("CASCADE_REPRO") == "1":
        temperature = 0.0

    # Explicit override wins; otherwise read env on every call so /settings
    # changes take effect immediately without a server restart.
    resolved = (provider or os.getenv("CASCADE_LLM_PROVIDER", "ollama")).lower()
    if resolved == "ollama":
        return _ollama(prompt, system, temperature, model, max_tokens)
    elif resolved == "anthropic":
        return _anthropic(prompt, system, temperature, model, max_tokens)
    elif resolved == "openai":
        return _openai(prompt, system, temperature, model, max_tokens)
    elif resolved == "google":
        return _google(prompt, system, temperature, model, max_tokens)
    elif resolved == "mock":
        return _mock(prompt, system)
    else:
        raise ValueError(
            f"Unknown LLM provider: '{resolved}'. Choose: ollama | anthropic | openai | google | mock"
        )


def _record(provider: str, model: str, prompt_toks: int, completion_toks: int, t_start: float) -> None:
    phase, agent_id = current_annotation()
    record(
        provider=provider,
        model=model,
        prompt_tokens=int(prompt_toks or 0),
        completion_tokens=int(completion_toks or 0),
        latency_ms=int((time.time() - t_start) * 1000),
        phase=phase,
        agent_id=agent_id,
    )


def _mock(prompt: str, system: str) -> str:
    """Deterministic offline provider for tests and CLI smoke runs.

    Returns a superset reaction JSON: it satisfies the agent-evaluation
    contract, and downstream consumers (report synthesis, council, analysts)
    all degrade gracefully on JSON that merely contains extra keys. Values are
    derived from a stable hash of the prompt so runs are repeatable but not
    uniform across agents.
    """
    t0 = time.time()
    digest = hashlib.sha256(prompt.encode("utf-8", errors="replace")).digest()
    # Map hash bytes onto the value ranges the engine expects.
    sentiment_delta = round((digest[0] / 255.0) * 0.8 - 0.4, 3)   # -0.4 .. 0.4
    intensity = round(0.2 + (digest[1] / 255.0) * 0.6, 3)          # 0.2 .. 0.8
    confidence = round(0.5 + (digest[2] / 255.0) * 0.4, 3)         # 0.5 .. 0.9
    actions = ["support", "oppose", "hedge", "escalate", "stay_silent"]
    action = actions[digest[3] % len(actions)]
    fault_line = None
    if digest[4] > 200:  # ~20% of agents surface a fault line
        fault_line = f"simulated tension axis {digest[4] % 7}"

    payload = {
        "action": action,
        "public_statement": f"[mock] Position statement ({action}, hash {digest[0]:02x}{digest[1]:02x}).",
        "private_reasoning": "[mock] Deterministic reasoning derived from prompt hash.",
        "sentiment_delta": sentiment_delta,
        "intensity": intensity,
        "confidence": confidence,
        "fault_line": fault_line,
        "score": round(4.0 + (digest[5] / 255.0) * 5.0, 1),
        "verdict": ["APPROVE", "REVISE", "KILL"][digest[6] % 3],
        "summary": "[mock] Summary text for synthesis-style consumers.",
    }
    text = json.dumps(payload)
    # Approximate token counts so cost/usage plumbing is exercised.
    _record("mock", "mock", len(prompt) // 4, len(text) // 4, t0)
    return text


def _ollama(prompt: str, system: str, temperature: float | None = None, model_override: str | None = None, max_tokens: int | None = None) -> str:
    import ollama  # type: ignore

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    model = model_override or os.getenv("OLLAMA_MODEL", "mistral")
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    client = ollama.Client(host=base_url)
    t0 = time.time()
    chat_kwargs: dict = {"model": model, "messages": messages}
    options: dict = {}
    if temperature is not None:
        options["temperature"] = float(temperature)
    if max_tokens is not None:
        options["num_predict"] = int(max_tokens)
    if os.getenv("CASCADE_REPRO") == "1":
        options["seed"] = _REPRO_SEED
    if options:
        chat_kwargs["options"] = options
    response = client.chat(**chat_kwargs)

    # SDK >= 0.3 returns a Pydantic model; older versions return a dict
    prompt_toks = completion_toks = 0
    try:
        prompt_toks = getattr(response, "prompt_eval_count", None) or 0
        completion_toks = getattr(response, "eval_count", None) or 0
        text = response.message.content.strip()
    except (AttributeError, TypeError):
        prompt_toks = response.get("prompt_eval_count", 0) or 0
        completion_toks = response.get("eval_count", 0) or 0
        text = response["message"]["content"].strip()

    _record("ollama", model, prompt_toks, completion_toks, t0)
    return text


def _anthropic(prompt: str, system: str, temperature: float | None = None, model_override: str | None = None, max_tokens: int | None = None) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is not set in .env — add your key to .env and restart the server.")
    model = model_override or os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5")
    client = _get_anthropic_client(api_key)
    kwargs = {"model": model, "max_tokens": int(max_tokens) if max_tokens is not None else 2048, "messages": [{"role": "user", "content": prompt}]}
    if system:
        kwargs["system"] = system
    if temperature is not None:
        kwargs["temperature"] = float(temperature)
    t0 = time.time()
    message = client.messages.create(**kwargs)
    usage = getattr(message, "usage", None)
    prompt_toks = getattr(usage, "input_tokens", 0) or 0
    completion_toks = getattr(usage, "output_tokens", 0) or 0
    _record("anthropic", model, prompt_toks, completion_toks, t0)
    return message.content[0].text.strip()


def _openai(prompt: str, system: str, temperature: float | None = None, model_override: str | None = None, max_tokens: int | None = None) -> str:
    from openai import OpenAI  # type: ignore

    model = model_override or os.getenv("OPENAI_MODEL", "gpt-4o")
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    t0 = time.time()
    create_kwargs: dict = {"model": model, "messages": messages, "max_tokens": int(max_tokens) if max_tokens is not None else 1024}
    if temperature is not None:
        create_kwargs["temperature"] = float(temperature)
    response = client.chat.completions.create(**create_kwargs)
    usage = getattr(response, "usage", None)
    prompt_toks = getattr(usage, "prompt_tokens", 0) or 0
    completion_toks = getattr(usage, "completion_tokens", 0) or 0
    _record("openai", model, prompt_toks, completion_toks, t0)
    return response.choices[0].message.content.strip()


def _google(prompt: str, system: str, temperature: float | None = None, model_override: str | None = None, max_tokens: int | None = None) -> str:
    import google.generativeai as genai  # type: ignore

    model_name = model_override or os.getenv("GOOGLE_MODEL", "gemini-1.5-pro")
    genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
    model = genai.GenerativeModel(model_name=model_name, system_instruction=system or None)
    t0 = time.time()
    generation_config: dict = {}
    if temperature is not None:
        generation_config["temperature"] = float(temperature)
    if max_tokens is not None:
        generation_config["max_output_tokens"] = int(max_tokens)
    gen_kwargs: dict = {"generation_config": generation_config} if generation_config else {}
    response = model.generate_content(prompt, **gen_kwargs) if gen_kwargs else model.generate_content(prompt)
    usage = getattr(response, "usage_metadata", None)
    prompt_toks = getattr(usage, "prompt_token_count", 0) or 0
    completion_toks = getattr(usage, "candidates_token_count", 0) or 0
    _record("google", model_name, prompt_toks, completion_toks, t0)
    return response.text.strip()
