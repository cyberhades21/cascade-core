"""Central environment configuration access.

All CASCADE_* environment reads go through these helpers so the full set of
knobs stays greppable in one place and parsing ("1"/"true"/"on") is uniform.
Provider-standard keys (ANTHROPIC_API_KEY, OLLAMA_BASE_URL, TAVILY_API_KEY, …)
are read where they are used, matching each SDK's conventions.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

_TRUTHY = {"1", "true", "yes", "on"}


def env_str(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip() if os.getenv(name) is not None else default


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in _TRUTHY


def env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    try:
        return int(raw) if raw not in (None, "") else default
    except (TypeError, ValueError):
        return default


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    try:
        return float(raw) if raw not in (None, "") else default
    except (TypeError, ValueError):
        return default


def repro_enabled() -> bool:
    return env_bool("CASCADE_REPRO", False)


def repro_seed() -> int:
    return env_int("CASCADE_REPRO_SEED", 42)
