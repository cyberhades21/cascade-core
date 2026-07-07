"""Negative-control (placebo) battery: runner + scorer.

Runs deliberately inert stimuli through the real engine and measures the flag
rate — severity distribution, % CRITICAL, fault-line/anomaly counts. A
well-calibrated engine should score these LOW with few or no fault lines;
any CRITICAL here is a false positive. Intended as a regression gate: run the
battery before and after an engine change and compare ``score_battery()``.

Persistence is inverted like ``analysis/war_room.py``: pass
``persist(sim_id, stimulus, result, status)`` and ``load(sim_id) -> dict | None``
rather than importing the API's store directly, so this module has no
dependency on the API layer.

Battery file: a JSON file with the same stimulus-item shape as a vertical
manifest's ``ui.stimulus_templates`` (``id``/``label``, ``text``, ``type``,
``issuing_entity``, ``scope``). Defaults to ``<vertical_dir>/placebo_stimuli.json``;
verticals opt in by adding one. No battery file, no output — this never runs
uninvited.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Callable

from ..vertical.context import VerticalContext
from .score import severity_summary

# Sims separated by more than this are considered separate battery runs.
_RUN_GAP_SECONDS = 1800  # 30 minutes


def default_battery_path(ctx: VerticalContext) -> Path:
    return ctx.dir / "placebo_stimuli.json"


def load_battery(path: str | Path) -> list[dict]:
    """Load the inert stimuli list (skips a leading ``_meta`` block, if any)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("stimuli", data) if isinstance(data, dict) else data
    return items or []


def run_battery(
    ctx: VerticalContext,
    persist: Callable[[str, dict, dict | None, str], None],
    path: str | Path | None = None,
    depth: str = "",
    limit: int | None = None,
    seed_file: str | None = None,
) -> list[str]:
    """Run the battery through the real engine and persist results. Returns sim ids.

    COSTS TOKENS (or wall-clock, on the mock provider) — one full simulation
    per stimulus. ``depth`` follows the vertical's own ``manifest.depth_tiers``
    keys; empty runs every declared tier.
    """
    from ..engine.engine import run_simulation

    battery_path = Path(path) if path else default_battery_path(ctx)
    if not battery_path.exists():
        raise FileNotFoundError(
            f"No placebo battery at '{battery_path}'. This vertical hasn't opted "
            "into the regression gate yet — add a placebo_stimuli.json (see "
            "verticals/corporate_risk/placebo_stimuli.json for the shape)."
        )
    battery = load_battery(battery_path)
    if limit:
        battery = battery[:limit]

    sim_ids: list[str] = []
    for item in battery:
        sim_id = f"SIM-PLACEBO-{uuid.uuid4().hex[:8].upper()}"
        stimulus = {
            "id": sim_id,
            "text": item["text"],
            "type": item.get("type", "event"),
            "issuing_entity": item.get("issuing_entity", ""),
            "scope": item.get("scope", "SYSTEM_WIDE"),
            "_placebo": True,
            "_placebo_id": item.get("id", ""),
        }
        if depth:
            stimulus["depth"] = depth
        print(f"  [placebo] running {item.get('id', sim_id)} …")
        try:
            result = run_simulation(stimulus, ctx=ctx, seed_file=seed_file)
            persist(sim_id, stimulus, result, "complete")
            n_fl = len(result.get("fault_lines") or [])
            print(f"  [placebo] {sim_id} -> fault_lines={n_fl}")
        except Exception as exc:  # keep the battery going; score what completed
            persist(sim_id, stimulus, None, "error")
            print(f"  [placebo] {sim_id} FAILED: {exc}")
        sim_ids.append(sim_id)

    return sim_ids


def find_placebo_sims(list_recent: Callable[..., list[dict]], limit: int = 500) -> list[dict]:
    """All completed placebo-tagged sims, newest first.

    ``list_recent`` mirrors ``store.list_simulations(status=..., limit=...) ->
    list[dict]``, each row carrying its original ``stimulus`` dict.
    """
    return [
        s for s in list_recent(status="complete", limit=limit)
        if (s.get("stimulus") or {}).get("_placebo")
    ]


def find_latest_placebo_run(list_recent: Callable[..., list[dict]]) -> list[dict]:
    """Only the sims from the most recent battery run.

    Runs are separated by gaps >= ``_RUN_GAP_SECONDS`` between consecutive
    sims (sorted by creation time). If all sims were run in one session,
    returns all of them.
    """
    sims = find_placebo_sims(list_recent)
    if not sims:
        return []
    sims_asc = sorted(sims, key=lambda s: s.get("created_at", 0))
    last_cut = 0
    for i in range(1, len(sims_asc)):
        gap = sims_asc[i].get("created_at", 0) - sims_asc[i - 1].get("created_at", 0)
        if gap >= _RUN_GAP_SECONDS:
            last_cut = i
    return sims_asc[last_cut:]


def score_battery(
    list_recent: Callable[..., list[dict]],
    sim_ids: list[str] | None = None,
    get: Callable[[str], dict | None] | None = None,
    latest: bool = False,
) -> dict:
    """Signal metrics over placebo sims (given ids, or all tagged ones).

    Pass ``latest=True`` to score only the most recent battery run (sims
    since the last 30-minute gap), ignoring earlier runs.
    """
    if sim_ids:
        assert get is not None, "score_battery(sim_ids=...) requires a `get` callable"
        sims = [s for s in (get(i) for i in sim_ids) if s]
    elif latest:
        sims = find_latest_placebo_run(list_recent)
    else:
        sims = find_placebo_sims(list_recent)

    summary = severity_summary([s for s in sims if s.get("result")])
    summary["note"] = (
        "Inert-stimulus battery: any detected fault lines here are false positives. "
        "Use as a regression gate — compare runs before/after an engine change."
    )
    return summary
