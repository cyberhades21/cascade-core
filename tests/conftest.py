"""Shared test fixtures.

Tests run against the synthetic fixture vertical with the mock LLM provider
and a throwaway database/memory dir, so the suite needs no network, no keys,
and leaves no state behind.

The DB path must be set BEFORE any cascade.api import (cascade.api.db.session
reads it at import time to build the engine singleton).
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

SYNTHETIC_VERTICAL = REPO_ROOT / "verticals" / "synthetic"

_TMP_DB = Path(tempfile.gettempdir()) / "cascade_test.db"
for _suffix in ("", "-wal", "-shm"):
    p = Path(str(_TMP_DB) + _suffix)
    if p.exists():
        p.unlink()
os.environ["CASCADE_DB_PATH"] = str(_TMP_DB)
os.environ.pop("CASCADE_AUTH", None)

os.environ.setdefault("CASCADE_LLM_PROVIDER", "mock")
os.environ.setdefault("CASCADE_VERTICAL_DIR", str(SYNTHETIC_VERTICAL))
os.environ.setdefault("CASCADE_WEB_SEARCH", "0")
os.environ.setdefault("CASCADE_VOICE_LAYER", "0")
os.environ.setdefault("CASCADE_MEMORY", "0")


@pytest.fixture(scope="session", autouse=True)
def _init_db():
    """Create the schema + seed admin once in the throwaway DB, so tests that
    use the event log directly (without the app fixture) have tables to write."""
    from cascade.api.auth import users
    from cascade.api.db import store
    store.init_db()
    users.seed_admin()


@pytest.fixture()
def app():
    from cascade.api.app import create_app
    return create_app(str(SYNTHETIC_VERTICAL))


@pytest.fixture()
def client(app):
    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        yield c
