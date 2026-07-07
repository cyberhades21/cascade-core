"""
Auth endpoints: login (sets JWT cookie), logout (clears it), me (whoami).

Login/logout/me are always reachable (never gated), so the SPA can present a
login screen and probe auth state even when enforcement is on.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response, status

from cascade.api.auth import users
from cascade.api.auth.security import (
    COOKIE_NAME,
    cookie_secure,
    create_token,
    decode_token,
    token_ttl_seconds,
)
from cascade.api.deps import auth_enabled
from cascade.api.schemas import (
    AuthUser,
    LoginRequest,
    LoginResponse,
    LogoutResponse,
    MeResponse,
)

router = APIRouter()


def _set_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        secure=cookie_secure(),
        samesite="lax",
        max_age=token_ttl_seconds(),
        path="/",
    )


@router.post("/api/auth/login", response_model=LoginResponse)
def login(req: LoginRequest, response: Response) -> dict:
    user = users.authenticate(req.username, req.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )
    token = create_token(sub=user["username"], role=user["role"], uid=user["id"])
    _set_cookie(response, token)
    return {
        "ok": True,
        "user": AuthUser(id=user["id"], username=user["username"], role=user["role"]),
    }


@router.post("/api/auth/logout", response_model=LogoutResponse)
def logout(response: Response) -> dict:
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/api/auth/me", response_model=MeResponse)
def me(request: Request) -> dict:
    enabled = auth_enabled()
    if not enabled:
        return {
            "authenticated": True,
            "auth_enabled": False,
            "user": AuthUser(id=0, username="local", role="admin"),
        }

    token = request.cookies.get(COOKIE_NAME)
    payload = decode_token(token) if token else None
    if not payload:
        return {"authenticated": False, "auth_enabled": True, "user": None}

    user = users.get_user(payload.get("sub", ""))
    if not user:
        return {"authenticated": False, "auth_enabled": True, "user": None}
    return {
        "authenticated": True,
        "auth_enabled": True,
        "user": AuthUser(id=user["id"], username=user["username"], role=user["role"]),
    }
