"""Auth + RBAC matrix. Enforcement is gated by CASCADE_AUTH; these tests flip
it per-case (the dependency reads the env at request time, so no app rebuild
needed)."""

from __future__ import annotations

import os

import pytest


@pytest.fixture()
def auth_on():
    os.environ["CASCADE_AUTH"] = "1"
    yield
    os.environ.pop("CASCADE_AUTH", None)


@pytest.fixture()
def viewer():
    from cascade.api.auth import users
    if not users.get_user("viewer_test"):
        users.create_user("viewer_test", "viewpw", "viewer")
    return "viewer_test"


# ── Disabled (default) ────────────────────────────────────────────────────────


def test_auth_disabled_me_is_synthetic_admin(client):
    body = client.get("/api/auth/me").json()
    assert body["authenticated"] is True
    assert body["auth_enabled"] is False
    assert body["user"]["role"] == "admin"


def test_auth_disabled_allows_protected_endpoints(client):
    assert client.get("/api/system/status").status_code == 200


# ── Enabled — real enforcement ────────────────────────────────────────────────


def test_anon_rejected_when_enabled(client, auth_on):
    assert client.get("/api/system/status").status_code == 401


def test_bad_credentials_rejected(client, auth_on):
    r = client.post("/api/auth/login", json={"username": "admin", "password": "wrong"})
    assert r.status_code == 401


def test_admin_login_grants_access(client, auth_on):
    r = client.post("/api/auth/login", json={"username": "admin", "password": "admin"})
    assert r.status_code == 200
    assert r.json()["user"]["role"] == "admin"
    # cookie now on the client jar
    assert client.get("/api/system/status").status_code == 200
    assert client.get("/api/auth/me").json()["authenticated"] is True


def test_viewer_authed_but_forbidden_from_admin_routes(client, auth_on, viewer):
    assert client.post("/api/auth/login", json={"username": viewer, "password": "viewpw"}).status_code == 200
    # authed -> can read
    assert client.get("/api/system/status").status_code == 200
    # admin-only -> forbidden (role gate fires before any .env write)
    r = client.post("/api/settings", json={})
    assert r.status_code == 403


def test_logout_clears_session(client, auth_on):
    assert client.post("/api/auth/login", json={"username": "admin", "password": "admin"}).status_code == 200
    assert client.get("/api/system/status").status_code == 200
    client.post("/api/auth/logout")
    client.cookies.clear()
    assert client.get("/api/system/status").status_code == 401


def test_password_hash_roundtrip():
    from cascade.api.auth.security import hash_password, verify_password
    h = hash_password("s3cret-üñïçødé")
    assert h != "s3cret-üñïçødé"
    assert verify_password("s3cret-üñïçødé", h)
    assert not verify_password("wrong", h)
