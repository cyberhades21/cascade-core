"""Vertical manifest schema and loader.

A *vertical* is a self-contained domain bundle: seed agents, prompt templates,
and the configuration that used to be hardcoded into the engine (agent-type
taxonomy, tier names, issuing entities, search behavior, report knobs).

The manifest lives at ``<vertical_dir>/vertical.json`` and is validated by the
pydantic models below. Everything has a sensible default so a minimal vertical
only declares its tiers, agent types, and seed file.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class Branding(BaseModel):
    product_name: str = "Cascade"
    subtitle: str = "Structured simulation intelligence"


class VerticalPaths(BaseModel):
    seed_file: str = "agents_seed.json"
    judges_file: str = "judges.json"
    voice_corpus: str | None = None
    templates_dir: str = "templates"


class Tier(BaseModel):
    id: float
    display_name: str


class Aggregation(BaseModel):
    """Member-rollup aggregation: this type's agents are evaluated as a
    roll-up over member agents instead of one LLM call per agent."""
    strategy: str = "member_rollup"
    member_type: str
    membership_attr: str  # attribute on the member naming its parent


class AgentTypeConfig(BaseModel):
    display_name: str = ""
    temperature: float | None = None
    search_enabled: bool = False
    # Attribute whose value groups agents of this type into factions
    # (peer visibility + negotiation grouping), e.g. "party" or "department".
    faction_key: str | None = None
    aggregation: Aggregation | None = None
    negotiates: bool = False
    # False = roll-up/administrative duplicates that should not be counted in
    # population-level aggregates (absorbs the minister/member double-count skip).
    counts_in_population: bool = True
    # How strictly this type may emit fault lines:
    #   "free"            — no mechanical gate
    #   "defect_only"     — nulled unless action is defect/mobilise
    #   "high_intensity"  — nulled when intensity < 0.5
    #   "amplification"   — framing/amplification dynamics (media-style actors)
    #   "community"       — structural community cleavages
    fault_line_policy: str = "free"
    # Run the belief-alignment validator on this type's reactions (needs
    # CASCADE_BELIEF_VALIDATE=1 too). Reserve for named public actors whose
    # documented record is worth enforcing.
    belief_validate: bool = False
    # Attribute names copied onto every reaction dict for reporting context.
    reaction_context_attrs: list[str] = Field(default_factory=list)


class IssuingEntity(BaseModel):
    id: str
    label: str
    group: str = ""
    # Exact-match aliases (upper-cased at lookup): "HR" -> dept_hr
    aliases: list[str] = Field(default_factory=list)
    # Free-text substring tokens implying this entity (checked after aliases).
    match_tokens: list[str] = Field(default_factory=list)


class SearchConfig(BaseModel):
    # Appended to entity search queries to scope results (the original engine
    # hardcoded its region here; a corporate vertical might use the company name).
    region_qualifier: str = ""
    # Search-backend locale hint (DuckDuckGo region code), e.g. "us-en".
    locale: str = "wt-wt"
    # Per-agent-type query templates; rendered with {name}, {region}.
    query_templates: dict[str, str] = Field(default_factory=dict)


class PropagationConfig(BaseModel):
    # [[source_type, target_type, factor]] — edges between these types are
    # scaled by factor (e.g. geographic neighbours couple more weakly).
    dampened_type_pairs: list[list] = Field(default_factory=list)

    def pairs_map(self) -> dict[tuple[str, str], float]:
        out: dict[tuple[str, str], float] = {}
        for entry in self.dampened_type_pairs:
            if len(entry) >= 2:
                factor = float(entry[2]) if len(entry) > 2 else 0.6
                out[(str(entry[0]), str(entry[1]))] = factor
        return out


class DerivedSensitivityRule(BaseModel):
    """Data-driven replacement for hardcoded attribute-threshold sensitivity
    tags (e.g. vote_margin < 3000 → "knife-edge-margin")."""
    attr: str
    op: str  # "lt" | "le" | "gt" | "ge" | "eq"
    value: float
    tag: str

    def applies(self, raw) -> bool:
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return False
        return {
            "lt": v < self.value,
            "le": v <= self.value,
            "gt": v > self.value,
            "ge": v >= self.value,
            "eq": v == self.value,
        }.get(self.op, False)


class UIConfig(BaseModel):
    scopes: list[dict] = Field(default_factory=list)
    simulation_depths: list[str] = Field(default_factory=lambda: ["FAST", "DEEP", "EXHAUSTIVE"])
    toggles: dict = Field(default_factory=dict)
    perspectives: list[dict] = Field(default_factory=list)
    stimulus_templates: list[dict] = Field(default_factory=list)


class VerticalManifest(BaseModel):
    name: str
    version: str = "0.1.0"
    description: str = ""
    branding: Branding = Field(default_factory=Branding)
    paths: VerticalPaths = Field(default_factory=VerticalPaths)

    tiers: list[Tier]
    agent_types: dict[str, AgentTypeConfig]

    issuing_entities: list[IssuingEntity] = Field(default_factory=list)
    # Entity currently "in power" / setting direction (ruling party, current
    # leadership). Used for disposition context and report incumbent facts.
    incumbent_entity_id: str = ""
    # Optional external-pressure actor (a regulator, a parent company, a
    # central government) referenced by the external_pressure prompt block.
    pressure_entity_id: str = ""
    # {issuer_id: [agent-id prefixes]} — agents whose id starts with a prefix
    # inherit their self-loyalty as loyalty to that issuer (absorbs the
    # state-unit → central-parent loyalty propagation).
    issuer_parents: dict[str, list[str]] = Field(default_factory=dict)

    # loyalty_scores key prefixes split into "affiliations" (allegiance) vs
    # "base composition" (who makes up your support), with display labels.
    affiliation_prefixes: list[str] = Field(default_factory=list)
    base_prefixes: list[str] = Field(default_factory=list)
    affiliation_label: str = "Your primary affiliations (1.0 = full allegiance, 0 = none)"
    base_label: str = "Your support-base composition (share of your base, NOT loyalty)"

    derived_sensitivity_rules: list[DerivedSensitivityRule] = Field(default_factory=list)

    search: SearchConfig = Field(default_factory=SearchConfig)
    voice_safe_vocab: list[str] = Field(default_factory=list)
    propagation: PropagationConfig = Field(default_factory=PropagationConfig)

    # Reaction action vocabulary offered to agents.
    actions: list[str] = Field(
        default_factory=lambda: [
            "support", "oppose", "silent", "mobilise", "conditional", "defect", "amplify",
        ]
    )
    # fault_line values containing these tokens (upper-cased match) are nulled —
    # generic virtue-signalling, not real cleavages.
    fault_line_banned_tokens: list[str] = Field(
        default_factory=lambda: [
            "TRANSPARENCY", "ACCOUNTABILITY", "DEMOCRATIC", "GOOD GOVERNANCE",
            "PUBLIC INTEREST", "NATIONAL INTEREST", "GOVERNANCE",
        ]
    )

    # Agent type whose reactions build the segment heatmap (a geographic or
    # organizational cross-section: districts, departments, regions). Empty =
    # no heatmap section in reports.
    heatmap_type: str = ""

    anomaly_detectors: list[str] = Field(
        default_factory=lambda: ["sentiment_outlier", "cross_pressure", "cluster_novelty"]
    )
    # Dotted module paths for fork-supplied extensions.
    extra_detectors_module: str = ""
    vertical_report_sections: str = ""

    # Rule-based action tables used by report recommendation fallbacks.
    headline_actions: dict[str, str] = Field(default_factory=dict)
    drift_actions: dict[str, str] = Field(default_factory=dict)

    # {depth_name: [tier ids]} — which tiers each simulation depth runs.
    # Depths not listed here run every declared tier.
    depth_tiers: dict[str, list[float]] = Field(default_factory=dict)

    ui: UIConfig = Field(default_factory=UIConfig)

    @model_validator(mode="after")
    def _check_types_have_tiers(self) -> "VerticalManifest":
        if not self.tiers:
            raise ValueError("vertical.json must declare at least one tier")
        if not self.agent_types:
            raise ValueError("vertical.json must declare at least one agent type")
        return self


def load_manifest(vertical_dir: str | Path) -> VerticalManifest:
    """Load and validate <vertical_dir>/vertical.json."""
    path = Path(vertical_dir) / "vertical.json"
    if not path.exists():
        raise FileNotFoundError(
            f"No vertical.json found in '{vertical_dir}'. "
            "Set CASCADE_VERTICAL_DIR to a directory containing a vertical bundle."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    return VerticalManifest.model_validate(data)
