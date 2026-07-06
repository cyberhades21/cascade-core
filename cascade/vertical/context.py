"""VerticalContext — the single object threaded through the engine.

Bundles the parsed manifest, template resolver, issuer resolver, and resolved
file paths. Entry points take it once (``run_simulation(ctx, …)``,
``Agent.from_dict(d, ctx)``, FastAPI ``app.state.vertical``); everything
downstream reaches it via the agent or the explicit ctx parameter.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

from .issuers import IssuerResolver
from .manifest import AgentTypeConfig, VerticalManifest, load_manifest
from .templates import TemplateResolver

# Fallback config for seed types not declared in the manifest: generic
# rendering, population-counted, no search. A warning is logged at load time.
_DEFAULT_TYPE = AgentTypeConfig()


class VerticalContext:
    def __init__(self, vertical_dir: str | Path):
        self.dir = Path(vertical_dir).resolve()
        self.manifest: VerticalManifest = load_manifest(self.dir)
        self.templates = TemplateResolver(self.dir / self.manifest.paths.templates_dir)
        self.issuers = IssuerResolver(self.manifest)

        self.tier_names: dict[float, str] = {
            t.id: t.display_name for t in self.manifest.tiers
        }
        self._dampened_pairs = self.manifest.propagation.pairs_map()

    # ── paths ────────────────────────────────────────────────────────────────

    @property
    def seed_path(self) -> Path:
        override = os.getenv("CASCADE_SEED_FILE", "").strip()
        raw = override or self.manifest.paths.seed_file
        p = Path(raw)
        return p if p.is_absolute() else self.dir / p

    @property
    def judges_path(self) -> Path:
        p = Path(self.manifest.paths.judges_file)
        return p if p.is_absolute() else self.dir / p

    @property
    def voice_corpus_path(self) -> Path | None:
        if not self.manifest.paths.voice_corpus:
            return None
        p = Path(self.manifest.paths.voice_corpus)
        return p if p.is_absolute() else self.dir / p

    # ── lookups ──────────────────────────────────────────────────────────────

    def type_config(self, agent_type: str) -> AgentTypeConfig:
        return self.manifest.agent_types.get(agent_type, _DEFAULT_TYPE)

    def known_type(self, agent_type: str) -> bool:
        return agent_type in self.manifest.agent_types

    def tier_display(self, tier: float) -> str:
        return self.tier_names.get(tier, f"TIER {tier:g}")

    def dampened_pairs(self) -> dict[tuple[str, str], float]:
        return self._dampened_pairs

    def incumbent_display(self) -> str:
        return self.issuers.display(self.manifest.incumbent_entity_id)

    # ── rendering ────────────────────────────────────────────────────────────

    def render_block(self, block: str, agent_type: str | None = None, **context) -> str:
        """Render a prompt block with manifest + branding always in scope."""
        context.setdefault("manifest", self.manifest)
        context.setdefault("branding", self.manifest.branding)
        context.setdefault("incumbent", self.incumbent_display())
        return self.templates.render(block, agent_type=agent_type, **context)

    # ── data loading ─────────────────────────────────────────────────────────

    def load_seed(self) -> list[dict]:
        return json.loads(self.seed_path.read_text(encoding="utf-8"))

    def load_voice_corpus(self) -> dict:
        p = self.voice_corpus_path
        if p is None or not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}


@lru_cache(maxsize=8)
def _cached_context(resolved_dir: str) -> VerticalContext:
    return VerticalContext(resolved_dir)


def get_vertical(vertical_dir: str | Path | None = None) -> VerticalContext:
    """Resolve the active vertical: explicit argument, else CASCADE_VERTICAL_DIR.

    Contexts are cached per resolved directory (a convenience for the CLI and
    tests; the API stores one on app.state instead).
    """
    raw = str(vertical_dir) if vertical_dir else os.getenv("CASCADE_VERTICAL_DIR", "").strip()
    if not raw:
        raise RuntimeError(
            "No vertical selected. Pass --vertical / vertical_dir, or set "
            "CASCADE_VERTICAL_DIR in the environment (.env)."
        )
    return _cached_context(str(Path(raw).resolve()))
