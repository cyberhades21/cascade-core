# Forking cascade-core for a new vertical

The delivery model for this engine: **each vertical is a whole-repo GitHub fork**
of cascade-core. Your fork owns its vertical bundle(s) and any frontend; it
pulls engine improvements from this repo via a normal upstream merge.

## 1. Fork and wire the upstream

```bash
# Fork on GitHub, then:
git clone git@github.com:<your-org>/<your-fork>.git
cd <your-fork>
git remote add upstream git@github.com:<origin-org>/cascade-core.git
git fetch upstream
```

## 2. Build your vertical

Copy the reference bundle and rename it:

```bash
cp -r verticals/corporate_risk verticals/<your_vertical>
```

Then work through [docs/VERTICAL_GUIDE.md](docs/VERTICAL_GUIDE.md). Point the
deployment at it:

```
CASCADE_VERTICAL_DIR=verticals/<your_vertical>
```

If you keep the `detectors.py` / `report_sections.py` extension modules, update
their dotted paths in your `vertical.json`
(`verticals.<your_vertical>.detectors`).

## 3. Pulling engine updates

```bash
git fetch upstream
git merge upstream/main
```

Merges stay cheap **if your fork respects the ownership boundary**:

| Path | Owner | Rule |
|---|---|---|
| `cascade/` | upstream | Don't edit in forks. If the engine needs a change, it needs a manifest field, a template block, or an extension hook — open an issue/PR upstream instead of patching locally. |
| `verticals/<yours>/` | fork | Entirely yours; upstream never touches it. |
| `verticals/synthetic/`, `verticals/corporate_risk/` | upstream | Reference material — copy, don't edit. |
| `tests/` | shared | Upstream tests run against `verticals/synthetic/`; add your own vertical's tests as new files rather than editing existing ones. |
| `frontend/`, deployment configs | fork | Upstream ships no frontend; anything you add here is merge-safe. |
| `.env` | fork (local) | Gitignored. `.env.example` is upstream's; keep your additions in a clearly marked block at the bottom. |

Two upstream promises keep this workable:

1. **No renames/moves inside `cascade/` after v0.1** — file history stays
   mergeable.
2. **The report JSON shape is a semver surface** — breaking changes to
   `docs/REPORT_CONTRACT.md` only land in a major version, so fork frontends
   don't silently break on a merge.

## 4. What to check after a merge

```bash
.venv/Scripts/python -m pytest                 # upstream suite (synthetic vertical)
CASCADE_LLM_PROVIDER=mock .venv/Scripts/python -m cascade.engine \
    --vertical verticals/<your_vertical> --stimulus "smoke test" --json > /dev/null
# if you maintain a placebo_stimuli.json (see docs/VERTICAL_GUIDE.md §6):
.venv/Scripts/python -m cascade.validation placebo --run --vertical verticals/<your_vertical>
.venv/Scripts/python -m cascade.validation placebo --score --vertical verticals/<your_vertical>
```

If upstream added manifest fields, they will have defaults — your
`vertical.json` keeps validating without edits. New prompt blocks fall back to
the built-in templates until you choose to override them.

## 5. Shipping an MVP from a fork

- Set `CASCADE_VERTICAL_DIR`, `CASCADE_LLM_PROVIDER` + provider key, and (for
  real deployments) `CASCADE_AUTH=1`, `CASCADE_SECRET_KEY`,
  `CASCADE_ADMIN_PASSWORD` in `.env`.
- Build your SPA into `cascade/api/_static/` (any framework; the API serves it
  single-origin) — or skip the frontend and use the API directly.
- `uvicorn cascade.api.main:app` behind your reverse proxy of choice.
- PDF export needs the `[pdf]` extra (`pip install -e .[pdf]`); on Windows,
  WeasyPrint additionally needs the GTK3 runtime. Without it the export
  endpoints return an actionable 503 and everything else works.
