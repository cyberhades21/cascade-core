"""Council judges — a self-contained roster system for the Council feature.

DELIBERATELY independent of ``base.Agent`` and the engine's seed loading: a
Council judge does NOT react to a stimulus or carry loyalty/sentiment/tier
mechanics. It *judges a proposal* through one analytical lens and emits a
verdict. Keeping judges separate from the actor roster is the whole point —
the Council renders an advisory expert judgment, not a population simulation.

Rosters live in the vertical bundle (``manifest.paths.judges_file``); each
vertical ships whichever benches make sense for its domain. The roster id is
the unit a Council run is keyed on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Judge:
    """One seat on the council. ``mandate`` is the system persona handed to the
    model; ``axis`` is the single dimension this judge scores; ``bio`` is the
    human-readable blurb shown in the UI / PDF."""

    id: str
    roster: str
    name: str
    title: str
    axis: str
    mandate: str
    bio: str = ""

    @classmethod
    def from_dict(cls, roster: str, d: dict) -> "Judge":
        return cls(
            id=str(d["id"]),
            roster=roster,
            name=str(d.get("name", d["id"])),
            title=str(d.get("title", "")),
            axis=str(d.get("axis", "")),
            mandate=str(d.get("mandate", "")),
            bio=str(d.get("bio", "")),
        )


@lru_cache(maxsize=8)
def _load_seed(judges_path: str) -> dict:
    raw = json.loads(Path(judges_path).read_text(encoding="utf-8"))
    return raw.get("rosters", {})


def roster_ids(judges_path: str | Path) -> list[str]:
    """All shipped roster ids, in seed order."""
    return list(_load_seed(str(judges_path)).keys())


def list_rosters(judges_path: str | Path) -> list[dict]:
    """``[{id, label, description, size, judges}]`` for the roster selector.
    ``judges`` is a lightweight list of ``{name, title}`` for the pre-run panel preview."""
    out: list[dict] = []
    for rid, r in _load_seed(str(judges_path)).items():
        raw_judges = r.get("judges", [])
        out.append({
            "id": rid,
            "label": r.get("label", rid),
            "description": r.get("description", ""),
            "size": len(raw_judges),
            "judges": [{"name": j.get("name", j["id"]), "title": j.get("title", "")} for j in raw_judges],
        })
    return out


def roster_label(judges_path: str | Path, roster_id: str) -> str:
    return _load_seed(str(judges_path)).get(roster_id, {}).get("label", roster_id)


def load_roster(judges_path: str | Path, roster_id: str) -> list[Judge]:
    """The judges of one roster. Raises KeyError for an unknown roster id."""
    rosters = _load_seed(str(judges_path))
    if roster_id not in rosters:
        raise KeyError(f"unknown council roster: {roster_id!r} (have: {list(rosters)})")
    return [Judge.from_dict(roster_id, j) for j in rosters[roster_id].get("judges", [])]
