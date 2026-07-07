from __future__ import annotations

import os
import time

from fastapi import APIRouter, Depends

from cascade.api.deps import get_vertical
from cascade.api.schemas import DebugLLMResponse, SystemStatusResponse
from cascade.api.services import sim_service as svc
from cascade.engine.engine import load_agents

router = APIRouter()


@router.get("/api/debug/llm", response_model=DebugLLMResponse)
def debug_llm() -> dict:
    """Test the LLM connection and return detailed diagnostics."""
    import traceback
    provider = os.getenv("CASCADE_LLM_PROVIDER", "ollama")
    model = os.getenv("OLLAMA_MODEL", "mistral") if provider == "ollama" else os.getenv(f"{provider.upper()}_MODEL", "")
    result = {"provider": provider, "model": model, "status": "unknown", "error": None, "response_preview": None}

    try:
        try:
            from ...llm.provider import get_llm_response
        except ImportError:
            from cascade.llm.provider import get_llm_response
        resp = get_llm_response('Reply with exactly: {"test": true}', system="You are a test assistant.")
        result["status"] = "ok"
        result["response_preview"] = resp[:200]
    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()

    if provider == "ollama":
        import urllib.request
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        try:
            with urllib.request.urlopen(f"{base}/api/tags", timeout=3) as r:
                import json as _json
                tags = _json.loads(r.read())
                result["ollama_available_models"] = [m["name"] for m in tags.get("models", [])]
                result["ollama_reachable"] = True
        except Exception as e:
            result["ollama_reachable"] = False
            result["ollama_error"] = str(e)

    return result


@router.get("/api/system/status", response_model=SystemStatusResponse)
def system_status(ctx=Depends(get_vertical)) -> dict:
    return {
        "engine_version": "0.1.0",
        "llm_provider": os.getenv("CASCADE_LLM_PROVIDER", "ollama"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "mistral"),
        "uptime_seconds": int(time.time() - svc.start_time),
        "latency_ms": None,
        "total_simulations": len(svc.simulations),
        "total_agents": len(load_agents(ctx)),
        "web_search_enabled": os.getenv("CASCADE_WEB_SEARCH", "1") != "0",
        "status": "operational",
    }
