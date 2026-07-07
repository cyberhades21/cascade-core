# corporate_risk — reference vertical

A fully worked example vertical for the Cascade engine: **Meridian Dynamics Inc.**,
a fictional mid-cap industrial-tech manufacturer (~12,000 staff) making
GridVault grid-storage batteries and industrial control systems. Every person,
company, outlet, and fund in this bundle is invented.

Use it two ways:

1. **Run it** to see what a complete vertical produces:

   ```bash
   CASCADE_LLM_PROVIDER=mock python -m cascade.engine \
       --vertical verticals/corporate_risk \
       --stimulus "Meridian Dynamics announces a 10% workforce reduction."
   ```

   (Swap `mock` for a real provider for real reactions; `mock` is deterministic
   and offline.)

2. **Copy it** as the starting point for your own vertical — see
   `docs/VERTICAL_GUIDE.md` at the repo root for the field-by-field guide.

## What this bundle demonstrates

| Feature | Where |
|---|---|
| Tier cascade | `vertical.json` tiers: LEADERSHIP → WORKFORCE SEGMENTS → DEPARTMENTS → MARKET & PRESS |
| Member roll-up aggregation | `department` type rolls up `employee_segment` members via `attributes.department`; Manufacturing/Engineering/Operations/Sales roll up, People & Culture and Finance have no members and evaluate as ordinary agents (both engine paths exercised) |
| Faction negotiation | `employee_segment` has `negotiates: true` grouped by `faction_key: department` (enable with `CASCADE_FACTION_NEGOTIATION=1`) |
| Segment heatmap | `heatmap_type: department` → the report's segment heatmap is a department-morale cross-section |
| Hand-tuned prompts | `templates/` — per-type identity/stakes/scaffold overrides plus a vertical-wide `master_frame.j2`; disposition/fault-line/contract blocks fall through to the built-ins |
| Fork-side detectors | `detectors.py` (`RETENTION RISK`, `ORGANIZING MOMENTUM`) via `extra_detectors_module` |
| Fork-side report section | `report_sections.py` (Department Morale Index) via `vertical_report_sections`, rendered generically by the PDF templates |
| Voice corpus | `voice_corpus.json` — documented-quote grounding for the CEO, CFO, activist investor, and union |
| Judge rosters | `judges.json` — corporate-flavoured analytical panel + red team for `/api/council` |
| External pressure | `pressure_entity_id: reg_safety` (Industrial Safety Authority) drives the external-pressure prompt block |
| Stimulus library | 9 scenarios: layoffs, recall, acquisition rumor, CEO exit, data breach, union drive, plant closure, earnings miss, whistleblower |

## Bundle layout

```
corporate_risk/
├── vertical.json          # manifest (validated by cascade/vertical/manifest.py)
├── agents_seed.json       # 25 agents: 5 leadership, 8 workforce segments,
│                          #   6 departments, 3 media, 3 investors
├── judges.json            # council rosters
├── voice_corpus.json      # per-agent documented quotes by topic
├── detectors.py           # extra anomaly detectors (dotted-path import)
├── report_sections.py     # extra report sections (dotted-path import)
└── templates/             # Jinja2 prompt overrides (per-type → vertical → builtin)
```

Note: `detectors.py` / `report_sections.py` are imported by dotted path
(`verticals.corporate_risk.detectors`), so the repo root must be on
`sys.path` — which it is for the CLI, the API, and pytest. If you rename the
vertical directory, update those two manifest fields.
