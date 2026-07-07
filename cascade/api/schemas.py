"""
Pydantic request and response models for the cascade API.
Single source of truth for all shapes — FastAPI generates OpenAPI from these.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


# ── Requests ──────────────────────────────────────────────────────────────────

class SimulationRequest(BaseModel):
    scenario_directive: str
    issuing_entity: str
    scope: str
    simulation_depth: str = ""
    custom_tiers: list[float] | None = None
    exclude_types: list[str] | None = None
    external_pressure: bool = False
    acting_for_perspective: str | None = None
    parent_sim_id: str | None = None
    opponent_tree: bool = False
    scenario_context: str | None = None


class RerunRequest(BaseModel):
    scenario_directive: str | None = None
    issuing_entity: str | None = None
    scope: str | None = None
    simulation_depth: str | None = None
    custom_tiers: list[float] | None = None
    exclude_types: list[str] | None = None
    external_pressure: bool | None = None
    acting_for_perspective: str | None = None
    scenario_context: str | None = None


class RelensRequest(BaseModel):
    perspective: str | None = None


class DeepSimulateRequest(BaseModel):
    move_idx: int
    opponent_idx: int = 0


class DevEvaluateRequest(BaseModel):
    agent_id: str
    scenario_directive: str
    issuing_entity: str = ""
    scope: str = "SYSTEM_WIDE"
    use_web_search: bool = False
    scenario_context: str | None = None
    fetch_event_briefing: bool = False


class VulnerabilityScanRequest(BaseModel):
    subject_id: str
    depth: str = ""
    custom_tiers: list[float] | None = None
    n_attacks: int = 5
    scenario_context: str | None = None
    exclude_types: list[str] | None = None


class VulnerabilityScanCreatedResponse(BaseModel):
    scan_id: str
    status: str
    poll_url: str


class VulnerabilityScanStatusResponse(BaseModel):
    scan_id: str
    subject_id: str
    status: str
    progress: dict[str, Any] | None = None
    completed_runs: list[dict[str, Any]] = []
    report: dict[str, Any] | None = None
    error: str | None = None


class WarRoomRequest(BaseModel):
    player_id: str
    opening_move: str
    rounds: int = 3
    depth: str = ""
    custom_tiers: list[float] | None = None
    scope: str = "SYSTEM_WIDE"
    scenario_context: str | None = None
    exclude_types: list[str] | None = None


class WarRoomCreatedResponse(BaseModel):
    room_id: str
    status: str
    poll_url: str


class WarRoomStatusResponse(BaseModel):
    room_id: str
    player_id: str
    status: str
    progress: dict[str, Any] | None = None
    completed_turns: list[dict[str, Any]] = []
    board: dict[str, Any] | None = None
    error: str | None = None


# ── Council (expert-panel judgment of a single policy/statement) ──────────────

class CouncilRequest(BaseModel):
    policy: str
    kind: str = "policy"
    roster_id: str = "analytical"
    mode: str = "RIGOROUS"
    scenario_context: str | None = None


class CouncilCreatedResponse(BaseModel):
    council_id: str
    status: str
    poll_url: str


class CouncilStatusResponse(BaseModel):
    council_id: str
    roster_id: str
    status: str
    progress: dict[str, Any] | None = None
    completed_judgments: list[dict[str, Any]] = []
    report: dict[str, Any] | None = None
    error: str | None = None


class ExtractResponse(BaseModel):
    """Extracted text from an uploaded PDF/Word/text document."""
    filename: str
    chars: int
    truncated: bool
    text: str


class CouncilRosterJudge(BaseModel):
    name: str
    title: str


class CouncilRoster(BaseModel):
    id: str
    label: str
    description: str
    size: int
    judges: list[CouncilRosterJudge] = []


class CouncilRostersResponse(BaseModel):
    rosters: list[CouncilRoster]


# ── Reports (Vulnerability Scans + War Rooms) ─────────────────────────────────

class ReportListItem(BaseModel):
    id: str
    kind: str
    created_at: str
    completed_at: str | None
    status: str
    target_id: str | None
    target_name: str | None
    title: str | None
    headline: str | None
    depth: str | None


class ReportListResponse(BaseModel):
    reports: list[ReportListItem]
    total: int
    limit: int
    offset: int


class ReportDetailResponse(BaseModel):
    id: str
    kind: str
    status: str
    created_at: str
    completed_at: str | None
    target_id: str | None
    target_name: str | None
    title: str | None
    headline: str | None
    depth: str | None
    request: dict[str, Any] | None = None
    report: dict[str, Any] | None = None


# ── Dashboard ─────────────────────────────────────────────────────────────────

class ActiveSimulationMetrics(BaseModel):
    latency_ms: float | None
    active_agents: int | None
    fault_lines_count: int


class ActiveSimulation(BaseModel):
    id: str
    name: str
    status: str
    description: str
    runtime_seconds: int
    metrics: ActiveSimulationMetrics


class RecentSimulation(BaseModel):
    id: str
    date: str
    title: str
    description: str
    severity: str
    severity_color: str
    status: str
    issuing_entity: str
    depth: str


class HeatmapSegment(BaseModel):
    name: str
    stability_level: str
    color: str
    sentiment: float
    active_issues: list[str]


class DashboardSystem(BaseModel):
    system_time_utc: str
    engine_version: str
    llm_provider: str
    total_agents: int


class DashboardResponse(BaseModel):
    region: str
    active_simulation: ActiveSimulation | None
    recent_simulations: list[RecentSimulation]
    heatmap: dict[str, list[HeatmapSegment]]
    system: DashboardSystem


# ── Simulations ───────────────────────────────────────────────────────────────

class SimulationCreatedResponse(BaseModel):
    id: str
    status: str
    created_at: str
    stream_url: str
    estimated_completion_seconds: int


class SimulationStatusResponse(BaseModel):
    id: str
    status: str
    error: str | None = None


class SimulationEventsResponse(BaseModel):
    id: str
    events: list[Any]


class SimulationControlResponse(BaseModel):
    id: str
    status: str


class SimulationListItem(BaseModel):
    id: str
    status: str
    severity: str
    issuing_entity: str | None
    text: str
    created_at: str


class SimulationListResponse(BaseModel):
    simulations: list[SimulationListItem]
    total: int


class SimulationHistoryItem(BaseModel):
    id: str
    parent_sim_id: str | None
    lens_of: str | None
    created_at: str
    completed_at: str | None
    status: str
    severity: str | None
    issuing_entity: str | None
    scope: str | None
    depth: str | None
    perspective: str | None
    text: str


class SimulationHistoryResponse(BaseModel):
    simulations: list[SimulationHistoryItem]
    total: int
    limit: int
    offset: int


class SimulationDetailResponse(BaseModel):
    id: str
    status: str
    parent_sim_id: str | None
    created_at: str
    stimulus: dict[str, Any]
    result: dict[str, Any] | None


class RelensResponse(BaseModel):
    id: str
    lens: str


class OpponentMovesResponse(BaseModel):
    sim_id: str
    opponent_move_tree: list[Any]


class DeepSimulateResponse(BaseModel):
    parent_sim_id: str
    child_sim_id: str
    opponent: str
    move: str
    stream_url: str


# ── Agents ────────────────────────────────────────────────────────────────────

class TierCountsResponse(BaseModel):
    counts: dict[str, int]
    total: int


class AgentListItem(BaseModel):
    id: str
    name: str
    type: str
    tier: float
    ctx: str


class AgentListResponse(BaseModel):
    agents: list[AgentListItem]


class DockAgent(BaseModel):
    id: str
    name: str
    type: str
    tier: float
    tier_label: str
    short_desc: str


class SeedSummaryResponse(BaseModel):
    faction_counts: dict[str, int]
    agent_faction: dict[str, str]
    tier_counts: dict[str, int]
    tier_names: dict[str, str]
    dock_agents: list[DockAgent]
    total_agents: int
    bulk_type: str
    bulk_count: int


class DossierFact(BaseModel):
    label: str
    value: Any
    kind: str


class DossierInsight(BaseModel):
    text: str
    tone: str


class AgentDossier(BaseModel):
    facts: list[DossierFact]
    insights: list[DossierInsight]


class AgentGraphNode(BaseModel):
    id: str
    name: str
    type: str
    tier: float
    current_sentiment: float
    rebel_tendency: float
    influence_weight: float
    color: str
    size: int
    faction: str
    loyalty_scores: dict[str, float]
    sensitivity_tags: list[str]
    dossier: AgentDossier


class AgentsGraphResponse(BaseModel):
    graph: dict[str, list[AgentGraphNode]]
    total_agents: int


class AgentPsychographics(BaseModel):
    loyalty_percent: int
    rebel_tendency_percent: int
    influence_percent: int


class AgentDetail(BaseModel):
    id: str
    name: str
    type: str
    tier: float
    tier_name: str
    attributes: dict[str, Any]
    sensitivity_nodes: list[str]
    current_sentiment: float
    historical_profile: Any
    behavioral_traits: Any
    psychographics: AgentPsychographics
    loyalty_scores: dict[str, float]
    influence_edges: Any
    influence_weight: float
    simulation_reaction_history: list[Any]
    dossier: AgentDossier


class AgentDetailResponse(BaseModel):
    agent: AgentDetail


# ── Dev tools ─────────────────────────────────────────────────────────────────

class DevAgentSummary(BaseModel):
    id: str
    name: str
    type: str
    tier: float


class LLMUsage(BaseModel):
    provider: str | None
    model: str | None
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: int
    cost_usd: float


class DevEvaluateResponse(BaseModel):
    agent: DevAgentSummary
    prompt: str
    reaction: dict[str, Any]
    # Optional: deterministic agents (e.g. tier-4 districts) and caught-fallback
    # paths make no recorded LLM call, so usage is absent. The Dev UI hides the
    # usage panel when this is null/empty.
    llm_usage: LLMUsage | None = None
    event_briefing: str = ""
    event_sources: list[dict[str, Any]] = []
    event_queries: list[str] = []


# ── Settings / Config ─────────────────────────────────────────────────────────

class SettingsResponse(BaseModel):
    llm_provider: str
    ollama_base_url: str
    ollama_model: str
    ollama_models_available: list[str]
    ollama_reachable: bool
    anthropic_model: str
    anthropic_key_set: bool
    openai_model: str
    openai_key_set: bool
    google_model: str
    google_key_set: bool
    web_search_enabled: bool
    tavily_key_set: bool
    tier_providers_raw: str
    tier_models_raw: str
    per_agent_search_all: bool
    event_llm_provider: str
    event_llm_model: str


class SettingsSaveResponse(BaseModel):
    ok: bool
    updated: list[str]


# ── System / Debug ────────────────────────────────────────────────────────────

class SystemStatusResponse(BaseModel):
    engine_version: str
    llm_provider: str
    ollama_model: str
    uptime_seconds: int
    latency_ms: float | None
    total_simulations: int
    total_agents: int
    web_search_enabled: bool
    status: str


class DebugLLMResponse(BaseModel):
    provider: str
    model: str
    status: str
    error: str | None
    response_preview: str | None


# ── Auth ──────────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    username: str
    password: str


class AuthUser(BaseModel):
    id: int
    username: str
    role: str


class LoginResponse(BaseModel):
    ok: bool
    user: AuthUser


class MeResponse(BaseModel):
    authenticated: bool
    auth_enabled: bool
    user: AuthUser | None = None


class LogoutResponse(BaseModel):
    ok: bool
