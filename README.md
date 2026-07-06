# cascade-core

A domain-agnostic multi-agent simulation engine. Feed it a **vertical** (a bundle of seed agents, prompt templates, and configuration) and a **stimulus** (an event, decision, or announcement), and it simulates how the system of actors reacts — surfacing fault lines, cascading pressure, and compound risk in a structured report.

cascade-core ships no domain of its own. Verticals — corporate risk, public affairs, market response, or anything else with named actors and competing loyalties — are built **on top of a fork of this repo**. See [FORKING.md](FORKING.md) for the fork workflow and [docs/VERTICAL_GUIDE.md](docs/VERTICAL_GUIDE.md) for how to build a vertical.

## Layout

- `cascade/` — the engine: agents, simulation loop, influence propagation, council review, reporting, LLM/ML plumbing, and a FastAPI scaffold.
- `verticals/synthetic/` — a minimal test-fixture vertical used by the test suite.
- `verticals/corporate_risk/` — the reference vertical: a fictional company facing layoffs, recalls, and other shocks. Copy this to start your own.
- `tests/` — pytest suite (runs against `verticals/synthetic/` with a mock LLM provider).
- `var/` — gitignored runtime state (SQLite DB, agent memory).

## Quick start

```bash
python -m venv .venv
.venv/Scripts/pip install -e .[dev]        # add ,pdf for PDF export (needs GTK on Windows)
cp .env.example .env                        # then fill in provider keys, or use the mock provider

# Run a simulation from the CLI with the built-in mock LLM:
CASCADE_LLM_PROVIDER=mock .venv/Scripts/python -m cascade.engine \
    --vertical verticals/corporate_risk --stimulus "Company announces 10% layoffs"

# Or boot the API:
.venv/Scripts/uvicorn cascade.api.main:app --port 8000
```

## Status

v0.1 — extracted engine core. See `docs/EXTRACTION_NOTES.md` for provenance.
