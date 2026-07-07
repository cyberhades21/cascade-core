from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root on sys.path when imported directly
_PROJECT_ROOT = Path(__file__).parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from cascade.api.auth import router as auth_router
from cascade.api.auth import users as auth_users
from cascade.api.db import store
from cascade.api.deps import get_current_user, require_role
from cascade.api.routers import (
    agents,
    council,
    dashboard,
    dev,
    ingest,
    reports,
    settings,
    simulations,
    system,
    vulnerability,
    war_room,
)

# Vite builds the React SPA into this directory (gitignored). It owns every
# non-API route single-origin; run `npm --prefix frontend run build` to produce
# it. The legacy HTML pages were removed at the React cutover.
_SPA_DIR = Path(__file__).parent / "_static"


def create_app(vertical_dir: str | None = None) -> FastAPI:
    from cascade.vertical.context import get_vertical

    ctx = get_vertical(vertical_dir)
    app = FastAPI(title=f"{ctx.manifest.branding.product_name} API", version="0.1.0")
    app.state.vertical = ctx

    store.init_db()
    auth_users.seed_admin()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Liveness probe — always open, registered before the SPA catch-all.
    @app.get("/health", include_in_schema=False)
    def health() -> dict:
        return {"status": "ok", "vertical": ctx.manifest.name}

    # Auth endpoints are always open (login/logout/me).
    app.include_router(auth_router.router)

    # Authenticated API surface. With CASCADE_AUTH unset these resolve to a
    # synthetic admin, so the legacy HTML frontend keeps working pre-cutover.
    authed = [Depends(get_current_user)]
    admin = [Depends(require_role("admin"))]
    app.include_router(dashboard.router, dependencies=authed)
    app.include_router(simulations.router, dependencies=authed)
    app.include_router(vulnerability.router, dependencies=authed)
    app.include_router(war_room.router, dependencies=authed)
    app.include_router(council.router, dependencies=authed)
    app.include_router(ingest.router, dependencies=authed)
    app.include_router(reports.router, dependencies=authed)
    app.include_router(agents.router, dependencies=authed)
    app.include_router(system.router, dependencies=authed)
    # settings GET/sim-options need any authed user; POST /api/settings is
    # admin-gated on its own route (it rewrites .env).
    app.include_router(settings.router, dependencies=authed)
    # Dev single-agent tools are admin-only.
    app.include_router(dev.router, dependencies=admin)

    # SPA serving (registered last so API routes always win). Single-origin: the
    # built React app owns every non-API route. If the build is missing we say so
    # clearly rather than 404-ing every page.
    if (_SPA_DIR / "index.html").is_file():
        _mount_spa(app)
    else:
        _mount_spa_missing(app)

    return app


def _mount_spa(app: FastAPI) -> None:
    """Serve the built React SPA single-origin: hashed assets from /assets, and a
    catch-all that returns index.html so client-side routing/deep links work."""
    assets_dir = _SPA_DIR / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="spa-assets")

    index_html = str(_SPA_DIR / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_catch_all(full_path: str):
        # Don't let the SPA swallow unmatched API/static requests.
        if full_path.startswith(("api/", "static/", "assets/")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = _SPA_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(index_html)


def _mount_spa_missing(app: FastAPI) -> None:
    """Fallback when the SPA hasn't been built: a clear 503 on app routes instead
    of a bare 404, while keeping unmatched API/static paths a normal 404."""

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_not_built(full_path: str):
        if full_path.startswith(("api/", "static/", "assets/")):
            raise HTTPException(status_code=404, detail="Not found")
        raise HTTPException(
            status_code=503,
            detail=(
                "Frontend not built. Build your fork's SPA into cascade/api/_static "
                "(or use the API directly)."
            ),
        )


app = create_app()
