# Extraction notes — provenance and decisions

cascade-core was extracted in mid-2026 from a working single-vertical
simulation product (a private repository; its domain was regional electoral
politics). That product remains the first consumer of the ideas here, but no
code flows from this repo back into it and none of its domain content ships
here. This document records what the extraction changed and why, so future
maintainers understand which shapes are load-bearing.

The extraction was executed in nine phases (P0 scaffold → P9 reference
vertical), one commit per phase — see `git log` for the boundaries.

## What the source system got right (ported as-is, structurally)

- **Tier-cascade evaluation**: agents react in ordered waves; later tiers see
  a *filtered* summary of earlier reactions rather than the full firehose.
- **Prompt-block assembly**: the agent prompt was already built from discrete
  named blocks in a fixed order. That made template dispatch a refactor, not a
  rewrite — each former per-type `if` branch became a Jinja template resolved
  per-type → vertical → builtin.
- **Data-driven judge rosters**: the council feature was already fully
  data-driven; it set the pattern the rest of the engine was refactored
  toward.
- **The seed envelope**: the 14-key agent schema (id/tier/type/name/attributes/
  sensitivity_tags/loyalty_scores/rebel_tendency/current_sentiment/
  influence_edges/influence_weight/historical_profile/behavioral_traits/_meta)
  was already generic and is retained as the permanent seed contract. The
  strongest evidence: dozens of source agents ran with *no* dedicated subclass,
  silently using the base agent — the built-in generic templates formalise
  exactly that fallback.

## What was welded to the first domain (and where it went)

| Source coupling | cascade-core replacement |
|---|---|
| Hardcoded agent-type taxonomy, per-type prompt `if`-chains (~1,500-line agent class) | `agents/base.py` (machinery) + `agents/blocks.py` (block builders) + vertical templates |
| Hardcoded tier names, temperatures, faction keys, data-directory path, incumbent default | `vertical.json` manifest fields (`cascade/vertical/manifest.py`) |
| ~40 hardcoded issuing entities + alias tables | `issuing_entities` in the manifest + `vertical/issuers.py` |
| Region-specific search queries and locale | `search.{region_qualifier, locale, query_templates}` |
| Domain vocabulary allow-list in the voice layer | `voice_safe_vocab` |
| Geographic-neighbour propagation dampener | `propagation.dampened_type_pairs` |
| Legislature-specific double-count skip | `counts_in_population: false` |
| Region-unit report cross-section | `heatmap_type` → generic segment heatmap |
| Domain anomaly detectors and report sections | built-in generic detectors + `extra_detectors_module` / `vertical_report_sections` hooks |
| Bloc-loyalty-drift analytics (rhetorical vs material) and seat modelling | **not ported** — inherently first-vertical concepts; they stay in that fork |
| `validation/` module (placebo battery, ground-truth scoring, verdict labels) | split: the placebo/severity-inflation regression gate is domain-agnostic and now lives in `cascade/validation/` (`placebo.py`, `score.py`, `python -m cascade.validation placebo`); ground-truth winner/calibration scoring and the verdict-label ledger depend on election-specific ground truth and were **not ported** |

## Decisions taken during extraction

- **Persistence inversion**: the analysis modules (war room, vulnerability
  scan) used to import the API's DB store directly — engine reaching *up* into
  the API. They now accept a `persist` callable; the API services inject the
  store, the CLI passes nothing.
- **Alembic dropped**: a fresh engine repo has no legacy databases to migrate;
  `store.init_db()` creates the schema. Forks that later need migrations can
  add alembic themselves.
- **Analysis endpoints for first-vertical analytics removed** from the API
  (their engine modules were not ported).
- **Optional heavy deps**: matplotlib/WeasyPrint/pypdf live in the `[pdf]`
  extra. Charts return `None` and PDF endpoints return actionable 503s when
  absent — nothing else degrades.
- **Mock provider added** (`CASCADE_LLM_PROVIDER=mock`): deterministic
  hash-derived JSON so the whole stack (CLI, API, tests) runs offline.
- **Env prefix**: all engine variables renamed to `CASCADE_*`;
  provider-standard keys (`ANTHROPIC_API_KEY`, `OLLAMA_*`, `TAVILY_API_KEY`)
  keep their canonical names.
- **Report contract frozen** at extraction time in
  [REPORT_CONTRACT.md](REPORT_CONTRACT.md) — fork frontends depend on it.

## The genericity gate

The extraction's blocking acceptance test: a case-insensitive repo-wide grep
for the source domain's tokens (regions, parties, community terms, office
names) over `cascade/`, `verticals/`, `tests/`, and `docs/` must return zero
hits. `tests/test_agent_prompt.py` enforces the same property dynamically on
every rendered prompt (its token list is stored reversed so the grep itself
stays clean). If you add engine code, keep it that way: domain words belong in
vertical bundles, never in `cascade/`.
