# cascade-core — Extraction Handoff Brief

## Goal

`cascade-core` is meant to become a **vanilla, vertical-agnostic simulation engine**, extracted from `C:\Project\Faultline.ai\faultline`. The Faultline codebase today is a single Python app that simulates political actors (Tamil Nadu electoral politics) reacting to events, with cascading influence effects, vote-bank drift, council/judge panels, and report generation.

The target model going forward: **cascade-core stays generic forever**. When a new vertical is needed (e.g. corporate risk, legal disputes, market intelligence), an engineering team **forks a vertical repo from cascade-core** and builds seed data + prompts + agent definitions on top of it — they do not fork Faultline.ai itself. Tamil Nadu politics becomes the *first* such vertical fork, consuming cascade-core rather than containing it.

This is deliberately **not** a single repo with config-swappable verticals — it's cascade-core (vanilla engine, evolves independently) + separate per-vertical repos that depend on / fork from it. How forks pull future core updates (package dependency vs. git subtree vs. submodule) is still an open decision — see "Open decisions" below.

## What already works well as a pattern (replicate this)

The **Council subsystem** in the current codebase (`faultline/agents/judge.py` + `faultline/simulation/council.py`, driven by `faultline/data/council/judges_seed.json`) is already vertical-agnostic: judges are fully data-driven, prompts pull from config, nothing about politics is hardcoded in the judge logic itself. Use this as the model for what the rest of the extraction should look like.

## Where the coupling actually lives (from a full audit of the current repo)

Verdict from auditing `C:\Project\Faultline.ai\faultline`: the codebase is **deeply coupled to the politics domain**, not just "generic engine + political data." Political concepts are baked into code logic, not only into data files. Concretely:

### 1. Engine core — `faultline/simulation/engine.py`
- Hardcodes the agent-type taxonomy: `_AGENT_CLASS_MAP` (state/party/mla/district/caste/class/influence), `engine.py:38-46`.
- Hardcodes tier display names, e.g. `"CASTE & COMMUNITY"`, `"PARTY LAYER"` — `engine.py:48-57`.
- Hardcodes the data directory path to `data/tamil_nadu` — `engine.py:36`.
- Hardcodes a system prompt declaring itself a "political simulation engine... in Tamil Nadu" — `engine.py:95-101`.
- Hardcodes a `"TVK"` ruling-party default — `engine.py:802`.
- `_faction_key()` branches on `party`/`caste`/`class` attribute names — `engine.py:141-149`.
- Minister/MLA double-counting logic specific to the TN legislature — `engine.py:875-888`.

### 2. Agent layer — `faultline/agents/*.py`, especially `base_agent.py`
- `CasteAgent`, `ClassAgent`, `PartyAgent`, `MlaAgent`, `DistrictAgent`, `StateAgent`, `InfluenceAgent` are thin subclasses, but the **real coupling lives in the shared `base_agent.py` (1567 lines)** that every subclass inherits:
  - `_identity_sentence()` branches on `self.type == "mla"/"party"/"district"/"caste"/"class"/"influence"` with hardcoded field names — `base_agent.py:452-649`.
  - `_ISSUER_ALIASES` / `_ID_TO_DISPLAY` hardcode ~25 real Tamil Nadu party names — `base_agent.py:46-162`.
  - `_stakes_block` / `_pick_thought_scaffold` hardcode reasoning per type keyed on fields like `vote_margin`, `caste_base`, `approval_rating`.
  - The master identity prompt is hardcoded: `"You are {name}, a real political actor in Tamil Nadu, India"` — `base_agent.py:296`.
- This is **not** a parameterized "generic dimension agent" — domain logic is baked into the class hierarchy and its shared base, not just configured via data.

### 3. Prompts — scattered as raw Python string literals, not templates
- `simulation/engine.py` — `_SYSTEM_PROMPT`.
- `simulation/opponent_tree.py:97,128` — "You are a Tamil Nadu political analyst...".
- `simulation/vulnerability_scan.py:99,126` — "You are a political risk analyst in Tamil Nadu...".
- `agents/belief_validator.py:31` — "fact-checking analyst specializing in Tamil Nadu politics".
- `llm/tools.py:240-244,282,311,330,470` — hardcoded search queries: "Tamil Nadu", "TVK Vijay", "DMK opposition", "AIADMK Edappadi Palaniswami".
- None of this is data/config-driven today — every one of these needs to become a template with vertical-supplied fill-ins.

### 4. Seed data schema
- `faultline/analysis/seed.py` itself is schema-agnostic (generic JSON load/cache/override, `seed.py:34-84`) — this part is already fine.
- But immediate consumers are not generic: `analysis/votebank.py` and `analysis/seats.py` hardcode `caste`/`party`/`vote_bank_state`/`rhetorical`/`material`/`caste_base`/`vote_margin` as first-class concepts in function signatures and logic, not just as data fields being read generically.
- `simulation/vote_bank_drift.py` is entirely built around the caste/party "rhetorical vs. material loyalty" concept baked into function names (`_is_sensitive_stimulus`, `apply_vote_bank_drift`) and hardcoded `agent.type != "caste"` / `"party"` checks throughout.
- **Open question to resolve during extraction**: are `votebank.py` / `seats.py` / `vote_bank_drift.py` generalizable into an abstract "loyalty drift between a bloc and an actor" concept usable by any vertical, or are they inherently TN-electoral-specific modules that simply don't ship in cascade-core (they stay behind in the Tamil Nadu vertical fork only)? This needs a decision, not just a mechanical extraction.

### 5. The `tamil_nadu` path is a hardcoded literal, not a config parameter
- `engine.py:36`, `seed.py:18`, `llm/tools.py:32` all hardcode `Path(__file__).parent / "data" / "tamil_nadu"`.
- Only override today is `FAULTLINE_SEED_FILE` (relative to that hardcoded dir, or an absolute path) — there's no `FAULTLINE_DATA_DIR`-style env var.

### 6. API layer has no vertical/dataset concept at all
- Every router (`api/routers/agents.py`, `dev.py`, `simulations.py`, `system.py`, `dashboard.py`) calls `load_agents()` with zero arguments — always the one hardcoded seed.
- No `vertical_id` / `dataset_id` field anywhere in `api/schemas.py` or routers.
- `pdf_comprehensive.html` / `pdf_styles.css` templates and `sim_service.py` also reference Tamil Nadu directly.

## What's genuinely reusable as-is (least work)
- `simulation/propagation.py` — operates on generic `influence_edges`/`relationships` dicts; only one `district↔district` type-check dampener is TN-specific (`propagation.py:105-106`).
- `simulation/opponent_tree.py`, `war_room.py`, `vulnerability_scan.py` — operate on generic reaction/report dicts structurally, but still contain `agent.type in ("party","state")` filters and hardcoded prompt strings that need externalizing.
- The Council subsystem (`agents/judge.py`, `simulation/council.py`) — already the right pattern, basically portable as-is.
- `analysis/seed.py` — generic loader, portable as-is.

## Concrete extraction work, roughly in order
1. **`base_agent.py`** — rewrite the prompt builder to be attribute/config-driven instead of `if self.type == "X"` branches with hardcoded field names. Externalize the system prompt and the party-alias table entirely (they don't belong in cascade-core at all).
2. **`engine.py`** — parameterize `_DATA_DIR`, `_TIER_NAMES`, `_AGENT_CLASS_MAP`, `_SYSTEM_PROMPT`, and remove the `"TVK"` hardcoded default. These become vertical-supplied config, not engine constants.
3. **Prompt strings** in `opponent_tree.py`, `vulnerability_scan.py`, `belief_validator.py`, `llm/tools.py` — externalize into templates with vertical-supplied fill-ins (analyst persona, domain framing, search query patterns).
4. **`vote_bank_drift.py` / `votebank.py` / `seats.py`** — decide: generalize to an abstract bloc-loyalty-drift module, or leave behind as Tamil-Nadu-vertical-only (not part of cascade-core).
5. **API layer** — if cascade-core ships an API layer at all (vs. verticals building their own), it needs a real `dataset`/`vertical` selector end-to-end. Otherwise this may not even belong in cascade-core.

## Open decisions (not yet made — need a call before/during planning)
1. **How do vertical forks pull future cascade-core updates?** Three options discussed: (a) cascade-core as an installable package/dependency (cleanest, but only works if verticals *extend* rather than *edit* core internals), (b) git subtree (tolerates verticals editing core files locally, supports real merges pulling upstream), (c) git submodule (clean version pinning, but fights local edits to the submodule). Given the "engineers fork and build MVP under deadline pressure" framing, (b) subtree is the current lean, but this isn't locked in.
2. **Does cascade-core include an API/server layer at all**, or just the simulation/agent/LLM core, leaving API surface to each vertical?
3. **Fate of vote-bank/electoral-margin modules** (see point 4 above).
4. **Naming**: repo is `cascade-core` (confirmed). Whether the public-facing name references "Faultline" lineage explicitly is still open — currently leaning toward keeping cascade-core brand-decoupled since it may be pitched/licensed beyond the Faultline product.

## Source repo for reference
`C:\Project\Faultline.ai\faultline` — read-only reference during extraction. Do not modify it as part of this work; the plan should be extraction-into-cascade-core, with decisions made later about whether/how Faultline.ai then migrates to depend on cascade-core versus staying as its own copy that diverges.
