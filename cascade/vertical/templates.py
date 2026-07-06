"""Prompt-template resolution for verticals.

Every prompt block the engine renders comes from a Jinja2 template, resolved
in this order (first hit wins):

  1. <vertical>/templates/types/<agent_type>/<block>.j2   — per-type override
  2. <vertical>/templates/<block>.j2                      — vertical-wide override
  3. cascade/vertical/builtin_templates/<block>.j2        — generic fallback

The built-in generic templates render any agent from the shared seed envelope
(id/tier/type/name/attributes/…), so a vertical only writes templates where it
wants hand-tuned language — everything else falls back gracefully. (The
original engine proved this: seed types with no dedicated subclass ran fine on
generic rendering.)
"""

from __future__ import annotations

from pathlib import Path

from jinja2 import ChoiceLoader, Environment, FileSystemLoader, TemplateNotFound

_BUILTIN_DIR = Path(__file__).parent / "builtin_templates"


class TemplateResolver:
    def __init__(self, vertical_templates_dir: Path | None):
        loaders = []
        if vertical_templates_dir and vertical_templates_dir.is_dir():
            loaders.append(FileSystemLoader(str(vertical_templates_dir)))
        loaders.append(FileSystemLoader(str(_BUILTIN_DIR)))
        self._env = Environment(
            loader=ChoiceLoader(loaders),
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=True,
        )
        self._env.filters["thousands"] = _thousands

    def render(self, block: str, agent_type: str | None = None, **context) -> str:
        """Render `block` with per-type → vertical → builtin resolution.

        Returns "" when no template exists anywhere (optional blocks like
        external_pressure simply disappear from the prompt).
        """
        names = []
        if agent_type:
            names.append(f"types/{agent_type}/{block}.j2")
        names.append(f"{block}.j2")
        for name in names:
            try:
                template = self._env.get_template(name)
            except TemplateNotFound:
                continue
            return template.render(**context)
        return ""

    def has(self, block: str, agent_type: str | None = None) -> bool:
        names = []
        if agent_type:
            names.append(f"types/{agent_type}/{block}.j2")
        names.append(f"{block}.j2")
        for name in names:
            try:
                self._env.get_template(name)
                return True
            except TemplateNotFound:
                continue
        return False


def _thousands(value) -> str:
    """Format 12400 → '12,400'; passes non-numerics through unchanged."""
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)
