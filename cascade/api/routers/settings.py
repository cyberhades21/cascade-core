from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter, Depends

from cascade.api.deps import get_vertical, require_role
from cascade.api.schemas import SettingsResponse, SettingsSaveResponse

router = APIRouter()


@router.get("/api/config/sim-options", response_model=None)
def sim_options(ctx=Depends(get_vertical)) -> dict:
    """UI option sets from the active vertical: issuing entities, scopes,
    depths, perspectives, stimulus templates, plus type/tier metadata so a
    frontend can build its pickers without hardcoding the domain."""
    m = ctx.manifest
    return {
        "vertical": {"name": m.name, "version": m.version, "description": m.description,
                     "branding": m.branding.model_dump()},
        "issuing_entities": [e.model_dump() for e in m.issuing_entities],
        "scopes": m.ui.scopes,
        "simulation_depths": m.ui.simulation_depths,
        "toggles": m.ui.toggles,
        "perspectives": m.ui.perspectives,
        "stimulus_templates": m.ui.stimulus_templates,
        "agent_types": {t: cfg.model_dump() for t, cfg in m.agent_types.items()},
        "tiers": [t.model_dump() for t in m.tiers],
    }


@router.get("/api/settings/ollama-models")
def get_ollama_models(base_url: str = "http://localhost:11434") -> dict:
    import urllib.request, json as _json
    models: list[str] = []
    reachable = False
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=3) as r:
            tags = _json.loads(r.read())
            models = [m["name"] for m in tags.get("models", [])]
            reachable = True
    except Exception:
        pass
    return {"models": models, "reachable": reachable}


@router.get("/api/settings", response_model=SettingsResponse)
def get_settings() -> dict:
    import urllib.request
    provider = os.getenv("CASCADE_LLM_PROVIDER", "ollama")
    ollama_base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_models: list[str] = []
    ollama_reachable = False
    try:
        with urllib.request.urlopen(f"{ollama_base}/api/tags", timeout=3) as r:
            import json as _json
            tags = _json.loads(r.read())
            ollama_models = [m["name"] for m in tags.get("models", [])]
            ollama_reachable = True
    except Exception:
        pass
    return {
        "llm_provider": provider,
        "ollama_base_url": ollama_base,
        "ollama_model": os.getenv("OLLAMA_MODEL", "mistral"),
        "ollama_models_available": ollama_models,
        "ollama_reachable": ollama_reachable,
        "anthropic_model": os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
        "anthropic_key_set": bool(os.getenv("ANTHROPIC_API_KEY", "")),
        "openai_model": os.getenv("OPENAI_MODEL", "gpt-4o"),
        "openai_key_set": bool(os.getenv("OPENAI_API_KEY", "")),
        "google_model": os.getenv("GOOGLE_MODEL", "gemini-1.5-pro"),
        "google_key_set": bool(os.getenv("GOOGLE_API_KEY", "")),
        "web_search_enabled": os.getenv("CASCADE_WEB_SEARCH", "1") != "0",
        "tavily_key_set": bool(os.getenv("TAVILY_API_KEY", "")),
        "tier_providers_raw": os.getenv("CASCADE_TIER_PROVIDERS", ""),
        "tier_models_raw": os.getenv("CASCADE_TIER_MODELS", ""),
        "per_agent_search_all": os.getenv("CASCADE_PER_AGENT_SEARCH_ALL", "0") == "1",
        "event_llm_provider": os.getenv("CASCADE_EVENT_LLM_PROVIDER", ""),
        "event_llm_model": os.getenv("CASCADE_EVENT_LLM_MODEL", ""),
    }


@router.post(
    "/api/settings",
    response_model=SettingsSaveResponse,
    dependencies=[Depends(require_role("admin"))],
)
def save_settings(body: dict) -> dict:
    env_path = Path(".env").resolve()
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []

    updates: dict[str, str] = {}
    if "llm_provider" in body:
        updates["CASCADE_LLM_PROVIDER"] = str(body["llm_provider"])
    if "ollama_model" in body:
        updates["OLLAMA_MODEL"] = str(body["ollama_model"])
    if "ollama_base_url" in body:
        updates["OLLAMA_BASE_URL"] = str(body["ollama_base_url"])
    if "anthropic_model" in body:
        updates["ANTHROPIC_MODEL"] = str(body["anthropic_model"])
    if "anthropic_api_key" in body and body["anthropic_api_key"]:
        updates["ANTHROPIC_API_KEY"] = str(body["anthropic_api_key"])
    if "openai_model" in body:
        updates["OPENAI_MODEL"] = str(body["openai_model"])
    if "openai_api_key" in body and body["openai_api_key"]:
        updates["OPENAI_API_KEY"] = str(body["openai_api_key"])
    if "google_model" in body:
        updates["GOOGLE_MODEL"] = str(body["google_model"])
    if "google_api_key" in body and body["google_api_key"]:
        updates["GOOGLE_API_KEY"] = str(body["google_api_key"])
    if "web_search_enabled" in body:
        updates["CASCADE_WEB_SEARCH"] = "1" if body["web_search_enabled"] else "0"
    if "tavily_api_key" in body and body["tavily_api_key"]:
        updates["TAVILY_API_KEY"] = str(body["tavily_api_key"])
    if "per_agent_search_all" in body:
        updates["CASCADE_PER_AGENT_SEARCH_ALL"] = "1" if body["per_agent_search_all"] else "0"
    if "event_llm_provider" in body:
        updates["CASCADE_EVENT_LLM_PROVIDER"] = str(body["event_llm_provider"])
    if "event_llm_model" in body:
        updates["CASCADE_EVENT_LLM_MODEL"] = str(body["event_llm_model"])
    if "tier_providers" in body:
        tp = body["tier_providers"]
        if isinstance(tp, dict):
            updates["CASCADE_TIER_PROVIDERS"] = ",".join(f"{k}:{v}" for k, v in tp.items() if v)
        elif isinstance(tp, str):
            updates["CASCADE_TIER_PROVIDERS"] = tp
    if "tier_models" in body:
        tm = body["tier_models"]
        if isinstance(tm, dict):
            updates["CASCADE_TIER_MODELS"] = ",".join(f"{k}:{v}" for k, v in tm.items() if v)
        elif isinstance(tm, str):
            updates["CASCADE_TIER_MODELS"] = tm

    written: set[str] = set()
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        key = stripped.split("=", 1)[0].strip()
        if key in updates:
            new_lines.append(f"{key}={updates[key]}")
            written.add(key)
        else:
            new_lines.append(line)
    for key, val in updates.items():
        if key not in written:
            new_lines.append(f"{key}={val}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    for key, val in updates.items():
        os.environ[key] = val

    return {"ok": True, "updated": list(updates.keys())}
