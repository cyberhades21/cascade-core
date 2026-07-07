"""
FastAPI dependencies: current-user resolution + role gating.

Enforcement is gated by ``CASCADE_AUTH``. While the legacy HTML frontend is
still served (pre-React-cutover) it has no login screen, so auth defaults to
**off**: every request resolves to a synthetic admin and ``require_role`` passes.
Set ``CASCADE_AUTH=1`` (once the SPA ships its login) to enforce real JWT
cookies and roles — no code change required.
"""

from __future__ import annotations

import os

from fastapi import Depends, HTTPException, Request, status

from cascade.api.auth import users
from cascade.api.auth.security import COOKIE_NAME, decode_token

_SYNTHETIC_ADMIN = {
    "id": 0,
    "username": "local",
    "role": "admin",
    "created_at": 0.0,
}


def auth_enabled() -> bool:
    return os.getenv("CASCADE_AUTH", "0") == "1"


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(request: Request) -> dict:
    """Resolve the caller. Synthetic admin when auth is disabled; otherwise
    decode the JWT cookie and load the user (401 if missing/invalid)."""
    if not auth_enabled():
        return dict(_SYNTHETIC_ADMIN)

    token = request.cookies.get(COOKIE_NAME)
    if not token:
        raise _unauthorized()
    payload = decode_token(token)
    if not payload:
        raise _unauthorized()

    user = users.get_user(payload.get("sub", ""))
    if not user:
        raise _unauthorized()
    return {k: v for k, v in user.items() if k != "hashed_password"}


def require_role(*roles: str):
    """Dependency factory: require the caller to hold one of ``roles``."""

    def _dep(user: dict = Depends(get_current_user)) -> dict:
        if user.get("role") not in roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Requires role: {', '.join(roles)}",
            )
        return user

    return _dep


def get_vertical(request: Request):
    """The active VerticalContext, resolved once at app startup."""
    return request.app.state.vertical
