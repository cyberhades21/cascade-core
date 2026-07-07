"""
Password hashing (bcrypt) + JWT issue/verify.

JWT travels in an httpOnly cookie (single-origin makes this trivial and avoids
token-in-localStorage). Tunables come from the environment so deployment can
override without code changes.
"""

from __future__ import annotations

import os
import time
from typing import Any

import bcrypt
import jwt

COOKIE_NAME = "cascade_token"
ALGORITHM = "HS256"

# 72 bytes is bcrypt's hard input limit; longer passwords are truncated to it.
_BCRYPT_MAX = 72


def _secret() -> str:
    key = os.getenv("CASCADE_SECRET_KEY", "")
    if not key:
        # Dev fallback — fine for local single-user use; set the env var in prod.
        key = "cascade-dev-insecure-secret-change-me"
    return key


def token_ttl_seconds() -> int:
    try:
        return int(os.getenv("CASCADE_TOKEN_TTL", str(7 * 24 * 3600)))
    except ValueError:
        return 7 * 24 * 3600


def cookie_secure() -> bool:
    """Send the cookie only over HTTPS when CASCADE_COOKIE_SECURE=1."""
    return os.getenv("CASCADE_COOKIE_SECURE", "0") == "1"


# ── Passwords ─────────────────────────────────────────────────────────────────


def hash_password(password: str) -> str:
    raw = password.encode("utf-8")[:_BCRYPT_MAX]
    return bcrypt.hashpw(raw, bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    try:
        raw = password.encode("utf-8")[:_BCRYPT_MAX]
        return bcrypt.checkpw(raw, hashed.encode("utf-8"))
    except Exception:
        return False


# ── JWT ───────────────────────────────────────────────────────────────────────


def create_token(*, sub: str, role: str, uid: int) -> str:
    now = int(time.time())
    payload = {
        "sub": sub,
        "role": role,
        "uid": uid,
        "iat": now,
        "exp": now + token_ttl_seconds(),
    }
    return jwt.encode(payload, _secret(), algorithm=ALGORITHM)


def decode_token(token: str) -> dict[str, Any] | None:
    try:
        return jwt.decode(token, _secret(), algorithms=[ALGORITHM])
    except jwt.PyJWTError:
        return None
