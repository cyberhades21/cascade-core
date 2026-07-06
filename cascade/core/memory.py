"""Per-agent reaction memory — JSON-backed, persists across simulations.

Each agent keeps the last 25 reactions so the LLM prompt can reference how
this agent has historically responded to similar stimuli.

Environment controls:
  CASCADE_MEMORY_DIR   — override the default storage directory (var/agent_memory)
  CASCADE_MEMORY=off   — disable all reads and writes (repro/placebo runs)
  CASCADE_MEMORY=global (default) — load the last N entries regardless of sim
  CASCADE_MEMORY=chain — load only entries from the ancestor sim chain;
                         caller must pass sim_ids=[parent_sim_id, ...] to
                         load_memory; useful for scenario chaining where
                         agents should remember their prior-sim stances
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

_DEFAULT_MEMORY_DIR = Path("var") / "agent_memory"
_MEMORY_CAP = 25  # entries kept per agent


def _memory_dir() -> Path:
    override = os.getenv("CASCADE_MEMORY_DIR", "")
    return Path(override) if override else _DEFAULT_MEMORY_DIR


def _memory_mode() -> str:
    """Returns 'global', 'chain', or 'off'."""
    mode = os.getenv("CASCADE_MEMORY", "global").lower()
    # Accept boolean-style values from .env ("1"/"0") alongside the named modes.
    if mode in ("0", "false", "off"):
        return "off"
    if mode in ("1", "true", ""):
        return "global"
    return mode


def _memory_enabled() -> bool:
    return _memory_mode() != "off"


def load_memory(agent_id: str, *, sim_ids: list[str] | None = None) -> list[dict]:
    """Load agent memory entries.

    In 'chain' mode (CASCADE_MEMORY=chain), only entries whose sim_id is in
    sim_ids are returned — so agents remember only their ancestor-chain stances,
    not reactions from unrelated sims. In 'global' mode (default), sim_ids is
    ignored and the last _MEMORY_CAP entries are returned.
    """
    if not _memory_enabled():
        return []
    p = _memory_dir() / f"{agent_id}.json"
    if not p.exists():
        return []
    try:
        history: list[dict] = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []

    if _memory_mode() == "chain" and sim_ids:
        history = [e for e in history if e.get("sim_id") in sim_ids]

    return history[-_MEMORY_CAP:]


def save_reaction(
    agent_id: str,
    reaction: dict,
    stimulus_text: str,
    *,
    sim_id: str | None = None,
) -> None:
    """Persist a reaction to the agent's memory file.

    sim_id should be the current simulation's ID so chain-mode filtering can
    scope memory to the ancestor chain in future scenario runs.
    """
    if not _memory_enabled():
        return
    d = _memory_dir()
    d.mkdir(parents=True, exist_ok=True)
    history = load_memory(agent_id)
    entry: dict = {
        "stimulus": stimulus_text[:120],
        "action": reaction.get("action"),
        "sentiment_delta": round(float(reaction.get("sentiment_delta", 0.0)), 3),
        "intensity": round(float(reaction.get("intensity", 0.0)), 3),
        "fault_line": reaction.get("fault_line"),
        "ts": int(time.time()),
    }
    if sim_id:
        entry["sim_id"] = sim_id
    history.append(entry)
    history = history[-_MEMORY_CAP:]
    (d / f"{agent_id}.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def clear_memory(agent_id: str) -> None:
    p = _memory_dir() / f"{agent_id}.json"
    if p.exists():
        p.unlink()
