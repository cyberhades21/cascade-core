from __future__ import annotations

import os
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy.engine import Engine

# Default lives at var/simulations.db (gitignored runtime state); override with
# CASCADE_DB_PATH (the test suite points this at a throwaway DB).
_DEFAULT_DB_PATH = Path("var") / "simulations.db"
DB_PATH = Path(os.getenv("CASCADE_DB_PATH", str(_DEFAULT_DB_PATH)))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _make_engine() -> Engine:
    engine = sa.create_engine(
        f"sqlite:///{DB_PATH}",
        connect_args={"check_same_thread": False},
        echo=False,
    )

    @sa.event.listens_for(engine, "connect")
    def _configure_sqlite(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")
        cur.execute("PRAGMA foreign_keys=ON")
        # The engine emits events from a ThreadPoolExecutor, so several threads
        # may write the durable event log at once. WAL allows one writer at a
        # time; busy_timeout makes the others wait instead of erroring with
        # "database is locked".
        cur.execute("PRAGMA busy_timeout=5000")
        cur.close()

    return engine


engine = _make_engine()
