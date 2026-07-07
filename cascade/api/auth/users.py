"""
User account store (SQLAlchemy Core over the ``users`` table) + admin seeding.
"""

from __future__ import annotations

import os
import time

import sqlalchemy as sa

from cascade.api.db.models import users
from cascade.api.db.session import engine

from .security import hash_password, verify_password

VALID_ROLES = ("admin", "analyst", "viewer")


def _row_to_user(row: dict | None) -> dict | None:
    if not row:
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "hashed_password": row["hashed_password"],
        "role": row["role"],
        "created_at": row["created_at"],
    }


def get_user(username: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(users).where(users.c.username == username)
        ).mappings().first()
    return _row_to_user(dict(row) if row else None)


def count_users() -> int:
    with engine.connect() as conn:
        return conn.execute(sa.select(sa.func.count()).select_from(users)).scalar() or 0


def create_user(username: str, password: str, role: str = "admin") -> dict:
    if role not in VALID_ROLES:
        raise ValueError(f"role must be one of {VALID_ROLES}")
    with engine.begin() as conn:
        conn.execute(
            sa.insert(users).values(
                username=username,
                hashed_password=hash_password(password),
                role=role,
                created_at=time.time(),
            )
        )
    return get_user(username)  # type: ignore[return-value]


def authenticate(username: str, password: str) -> dict | None:
    """Return the user dict on valid credentials, else None."""
    user = get_user(username)
    if not user or not verify_password(password, user["hashed_password"]):
        return None
    return user


def seed_admin() -> None:
    """Create the initial admin if no users exist. Idempotent — safe each startup.

    Password from ``CASCADE_ADMIN_PASSWORD`` (default ``admin``); username from
    ``CASCADE_ADMIN_USER`` (default ``admin``).
    """
    if count_users() > 0:
        return
    # A blank value in .env (CASCADE_ADMIN_PASSWORD=) must fall back to the
    # default, never seed an empty password.
    username = os.getenv("CASCADE_ADMIN_USER") or "admin"
    password = os.getenv("CASCADE_ADMIN_PASSWORD") or "admin"
    create_user(username, password, role="admin")
    print(f"[cascade] Seeded initial admin user '{username}'.", flush=True)
