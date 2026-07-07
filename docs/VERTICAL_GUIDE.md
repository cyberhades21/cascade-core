# Building a vertical

A **vertical** is a self-contained domain bundle the engine loads at runtime.
The engine ships zero domain knowledge; everything actor- or domain-specific
lives in your vertical directory:

```
verticals/<name>/
├── vertical.json        # manifest — validated by cascade/vertical/manifest.py
├── agents_seed.json     # the actors
├── judges.json          # council rosters (optional feature, required file shape)
├── voice_corpus.json    # optional: documented quotes per actor
├── detectors.py         # optional: extra anomaly detectors
├── report_sections.py   # optional: extra report sections
└── templates/           # optional: Jinja2 prompt overrides
```

Start by copying `verticals/corporate_risk/` (a complete worked example) or
`verticals/synthetic/` (the minimal shape). Select the active vertical with
`CASCADE_VERTICAL_DIR`, the CLI's `--vertical`, or `create_app(vertical_dir=…)`.

---

## 1. The manifest (`vertical.json`)

Validated by the pydantic models in `cascade/vertical/manifest.py` — that file
is the authoritative field reference; this section explains intent. Everything
except `name`, `tiers`, and `agent_types` has a working default.

### Tiers

Ordered evaluation waves. Lower ids react first; later tiers see a filtered
summary of what earlier tiers did.

```json
"tiers": [
  { "id": 1,   "display_name": "LEADERSHIP" },
  { "id": 2,   "display_name": "WORKFORCE SEGMENTS" },
  { "id": 2.5, "display_name": "DEPARTMENTS" },
  { "id": 3,   "display_name": "MARKET & PRESS" }
]
```

Fractional ids are fine — use them to slot a wave between existing ones.
`depth_tiers` maps simulation depths to tier subsets (e.g. `"FAST": [1, 3]`).

### Agent types

One entry per behavioural class of actor. The knobs, roughly in order of how
much they change behaviour:

- `search_enabled` — ground this type's reactions with live web search (only
  meaningful for real, documented actors).
- `faction_key` — attribute whose value groups agents into blocs (peer
  visibility, latent-dissent rollups, and negotiation grouping).
- `negotiates` — with `CASCADE_FACTION_NEGOTIATION=1`, agents of this type run
  a second negotiation round within their faction.
- `aggregation` — member-rollup: this type's agents synthesise their reaction
  deterministically from already-evaluated members instead of an LLM call.
  `member_type` names the member agent type; `membership_attr` names the
  member attribute that holds the parent's **agent id or name**. Members must
  sit in an earlier tier than the aggregate. An aggregate with no members
  falls back to a normal LLM evaluation.
- `counts_in_population` — set false for roll-ups/observers so they don't
  double-count in population-level sentiment percentages.
- `fault_line_policy` — how strictly the type may emit fault lines: `free`,
  `defect_only`, `high_intensity`, `amplification` (media-style framing
  actors), `community` (structural cleavages).
- `belief_validate` — run the belief-alignment validator on this type
  (requires `CASCADE_BELIEF_VALIDATE=1`; reserve for named public actors with
  a documented record).
- `reaction_context_attrs` — attribute names copied onto every reaction dict.
  **If the type is a roll-up member, its `membership_attr` must be listed
  here** — that's how the aggregate finds its members' reactions.

### Issuing entities

Who can issue a stimulus. `aliases` are exact upper-cased matches; `match_tokens`
are substring hints. If an issuing entity **is** one of your agents, give it the
same id — the engine then puts that agent in issuer/defender mode ("defend your
own announcement") instead of having it react to itself.

Related fields: `incumbent_entity_id` (who currently sets direction),
`pressure_entity_id` (the external-pressure actor for the optional
`external_pressure` prompt block), `issuer_parents` (id-prefix → issuer loyalty
inheritance).

### Loyalty prefixes

`loyalty_scores` keys are split for display into allegiances
(`affiliation_prefixes`) vs base composition (`base_prefixes`). Pick id
prefixes for your seed and declare them once.

### Reporting knobs

- `heatmap_type` — the agent type whose reactions form the report's segment
  heatmap (a geographic or organisational cross-section). Empty = no heatmap.
- `anomaly_detectors` — which built-ins run (`sentiment_outlier`,
  `cross_pressure`, `cluster_novelty`).
- `extra_detectors_module` — dotted path to a module exposing
  `detect(reactions, report_parts, ctx) -> list[dict]`.
- `vertical_report_sections` — dotted path to a module exposing
  `build_sections(report, ctx) -> dict`; sections shaped
  `{title, summary, rows: [{label, value}]}` render automatically in the PDF.
- `headline_actions` — overrides for the rule-based action table keyed by
  anomaly text prefix (used when the LLM implication call is unavailable).
- `fault_line_banned_tokens` — fault-line labels containing these tokens are
  nulled as virtue-signalling rather than real cleavages.

Dotted-path modules are imported with the repo root on `sys.path`, so
`verticals/` and your bundle need `__init__.py` files (the reference bundle
has them).

### Search, voice, propagation

- `search.region_qualifier` — appended to every entity search query (your
  company/region name); `search.locale` — backend locale hint;
  `search.query_templates` — per-type query patterns with `{name}`/`{region}`.
- `voice_safe_vocab` — proper nouns the voice layer may use even though they
  don't appear in the report data (product names, site names).
- `propagation.dampened_type_pairs` — `[[source_type, target_type, factor]]`
  edges scaled down (e.g. peer segments couple weakly).

### UI block

Served verbatim by `/api/config/sim-options` for whatever frontend your fork
builds: `scopes`, `simulation_depths`, `perspectives`, `stimulus_templates`
(give 5–10 ready-made scenarios — they double as documentation of what your
vertical is for).

---

## 2. The seed (`agents_seed.json`)

A JSON array; every agent uses the same envelope regardless of type:

| Field | Meaning |
|---|---|
| `id`, `tier`, `type`, `name` | identity + where in the cascade it evaluates |
| `attributes` | free-form dict: everything domain-specific lives here, including `relationships` (id → -1..+1) and any `faction_key`/`membership_attr` values |
| `sensitivity_tags` | topics this actor reacts strongly to |
| `loyalty_scores` | id → 0..1 allegiances (keys use your declared prefixes) |
| `rebel_tendency` | 0..1 — likelihood of breaking from their side's line |
| `current_sentiment` | -1..1 baseline toward the incumbent direction |
| `influence_edges` | agent ids this actor's reaction propagates to |
| `influence_weight` | 0..1 propagation strength |
| `historical_profile` | 2–3 sentences of grounding prose — the single highest-leverage field for reaction quality |
| `behavioral_traits` | short kebab-case descriptors |

Seed-quality rules of thumb, learned the hard way:

- **Give every agent a concrete grievance or stake**, not a role description.
  "Wages frozen two cycles while output rose 20%" simulates; "manufacturing
  workers" doesn't.
- Relationships and influence edges should reference real seed ids — dangling
  ids are silently ignored, so validate (see §5).
- Vary `rebel_tendency` and `current_sentiment` across a bloc, or the whole
  bloc reacts as one agent.
- `derived_sensitivity_rules` in the manifest can auto-tag agents from numeric
  attributes (e.g. `morale_score < 40 → "morale-critical"`), so you don't
  hand-maintain tags that follow from data.

## 3. Prompt templates (`templates/`)

Every prompt block is a Jinja2 template resolved per-type → vertical-wide →
built-in generic:

```
templates/types/<agent_type>/<block>.j2    # per-type override
templates/<block>.j2                       # vertical-wide override
cascade/vertical/builtin_templates/<block>.j2   # generic fallback
```

Blocks: `system_prompt`, `master_frame`, `identity`, `stakes`, `disposition`,
`scaffold`, `fault_line`, `response_contract`, `external_pressure`. The
built-ins render any agent from the seed envelope, so a new vertical runs with
**zero templates** — override only where hand-tuned language buys realism.
Highest-leverage overrides, in order: `identity` (who am I), `scaffold` (the
4 reasoning questions), `stakes`, `master_frame`.

Template context: every block gets `agent`, `manifest`, `branding`,
`incumbent`; `identity` adds `type_display`; `stakes` adds `stimulus` +
`stake_lines`; `scaffold` adds `issuer_display` (emit one question per line,
max 4 are used); `disposition` adds the computed sentiment/rebel descriptors.
A `thousands` filter is available (`{{ 12400 | thousands }}` → `12,400`).

## 4. Judges, voice corpus

- `judges.json` — rosters for the council feature:
  `{"rosters": {"<id>": {label, description, judges: [{id, name, title, axis,
  mandate, bio}]}}}`. Keep mandates adversarially specific; a plenary "Full
  Bench" entry is synthesised automatically.
- `voice_corpus.json` — `{agent_id: {topic: [{date, context, quote}]}}`.
  Topics match against stimulus text; matched quotes anchor the actor's tone.
  For fictional verticals, write quotes that encode the actor's on-record
  commitments (they become constraints the simulation can test).

## 5. Verifying a vertical

```bash
# Manifest + seed integrity
python - <<'PY'
from cascade.vertical.context import get_vertical
ctx = get_vertical("verticals/<name>")
seed = ctx.load_seed()
ids = {a["id"] for a in seed}
dangling = {e for a in seed for e in a.get("influence_edges", []) if e not in ids}
assert not dangling, f"dangling influence_edges: {dangling}"
print("OK:", ctx.manifest.name, len(seed), "agents")
PY

# Deterministic offline end-to-end run
CASCADE_LLM_PROVIDER=mock python -m cascade.engine \
    --vertical verticals/<name> --stimulus "smoke test" --json > report.json
```

Then read the report: does the heatmap have your segments, did aggregates roll
up (`aggregated_from` on their reactions), did your issuing entity resolve
(`stimulus._issuing_entity_id`), did your `vertical_sections` appear? After
that, swap `mock` for a real provider and judge the prose.

The report's JSON shape is locked in [REPORT_CONTRACT.md](REPORT_CONTRACT.md) —
build your frontend against that, not against incidental fields.

## 6. The placebo battery (optional, recommended)

`cascade/validation/` is a severity-inflation regression gate: it runs
deliberately inert stimuli — routine housekeeping, no real stakes — through
the full engine and scores how often they still come back CRITICAL. A
well-calibrated vertical should score these LOW/ELEVATED with few fault
lines; a rising CRITICAL rate on inert input means the engine (or your
prompts/detectors) are inflating severity, not that the world changed.

Add `<vertical_dir>/placebo_stimuli.json` (see
`verticals/corporate_risk/placebo_stimuli.json` for the shape — same item
fields as `ui.stimulus_templates`) and run:

```bash
CASCADE_LLM_PROVIDER=mock python -m cascade.validation placebo --run --vertical verticals/<name>
python -m cascade.validation placebo --score --vertical verticals/<name>
```

No battery file, no output — this is opt-in per vertical. Re-run it after any
prompt, manifest, or detector change as a before/after comparison, the same
way you'd run a test suite.
