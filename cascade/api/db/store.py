"""
SQLite persistence layer — SQLAlchemy Core rewrite of simulation/store.py.
Public interface is identical; only the internals changed.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from .models import metadata, reports, simulations


def _engine_version() -> str:
    """Best-effort short git sha for the running checkout; 'unknown' on any failure
    (e.g. not a git checkout, git not on PATH) — must never raise."""
    try:
        from ... import __version__ as pkg_version
    except Exception:
        pkg_version = "0.0.0"
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=2, check=True,
        ).stdout.strip()
    except Exception:
        sha = "unknown"
    return f"{pkg_version}+{sha}"


_ENGINE_VERSION = _engine_version()

_DISCLAIMER = (
    "This report is entirely the output of simulated AI agents. Real names denote "
    "modeled representations, not the actual persons or organizations. Nothing herein "
    "is a directive, endorsement, or instruction to any real party. Decision-support "
    "only, not prediction."
)


def _canonical_input_hash(stimulus: dict) -> str:
    """Stable sha256 over the stimulus, independent of key order — same inputs
    always hash the same, so this is a verifiable 'these exact inputs produced
    this exact report' receipt."""
    canonical = json.dumps(stimulus, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def attach_provenance(result: dict | None, stimulus: dict, created_at: float) -> dict | None:
    """Stitch a provenance block into a report body, in place on a copy.

    Public because both the durable-store read paths below AND the live
    in-memory registries (e.g. council_service.councils, which serve a
    completed report before/without a store round-trip) need to stamp the
    same receipt. ``created_at`` should be an immutable creation-time epoch
    (a DB row's created_at, or an in-memory record's created_at set once at
    submission) — NOT the report's own build-time ``timestamp`` field. This is
    what makes the provenance a receipt rather than a self-reported string: it
    is pinned to a value the report body itself cannot influence after the fact.
    """
    if result is None:
        return None
    out = dict(result)
    out["synthetic"] = True
    out["disclaimer"] = _DISCLAIMER
    out["provenance"] = {
        "created_at": created_at,
        "input_hash": _canonical_input_hash(stimulus),
        "engine_version": _ENGINE_VERSION,
    }
    return out


def _extract_llm_summary(result: dict | None) -> tuple[str | None, str | None, int | None, int | None]:
    """Pull (provider, model, total_calls, total_tokens) from result llm_usage summary."""
    if not result:
        return None, None, None, None
    summary = result.get("llm_usage", {}).get("summary", {})
    if not summary:
        return None, None, None, None
    by_provider: dict = summary.get("by_provider", {})
    by_model: dict = summary.get("by_model", {})
    provider = next(iter(by_provider), None)
    model = next(iter(by_model), None)
    return provider, model, summary.get("calls"), summary.get("total_tokens")
from .session import engine


# ── Bootstrap ─────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create all tables if they don't already exist. Safe to call on every startup."""
    metadata.create_all(engine, checkfirst=True)
    with engine.connect() as conn:
        conn.execute(sa.text("CREATE INDEX IF NOT EXISTS idx_sims_created  ON simulations(created_at DESC)"))
        conn.execute(sa.text("CREATE INDEX IF NOT EXISTS idx_sims_severity ON simulations(severity)"))
        conn.execute(sa.text("CREATE INDEX IF NOT EXISTS idx_sims_parent   ON simulations(parent_sim_id)"))
        conn.execute(sa.text("CREATE INDEX IF NOT EXISTS idx_events_sim_seq ON events(sim_id, seq)"))
        conn.execute(sa.text("CREATE INDEX IF NOT EXISTS idx_reports_kind_created ON reports(kind, created_at DESC)"))
        conn.commit()


# ── Writes ────────────────────────────────────────────────────────────────────

def save_simulation(
    sim_id: str,
    stimulus: dict,
    result: dict | None,
    status: str,
    parent_sim_id: str | None = None,
    created_at: float | None = None,
) -> None:
    severity = None

    text_preview = stimulus.get("text", "")[:160]
    completed_at = time.time() if status in ("complete", "error", "stopped") else None
    result_json = json.dumps(result) if result is not None else None
    stimulus_json = json.dumps(stimulus)
    llm_provider, llm_model, total_calls, total_tokens = _extract_llm_summary(result)

    stmt = sqlite_insert(simulations).values(
        id=sim_id,
        parent_sim_id=parent_sim_id,
        created_at=created_at or time.time(),
        completed_at=completed_at,
        status=status,
        stimulus_json=stimulus_json,
        result_json=result_json,
        severity=severity,
        issuing_entity=stimulus.get("issuing_entity"),
        scope=stimulus.get("scope"),
        depth=stimulus.get("depth"),
        perspective=stimulus.get("_perspective"),
        text_preview=text_preview,
        llm_provider=llm_provider,
        llm_model=llm_model,
        total_calls=total_calls,
        total_tokens=total_tokens,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["id"],
        set_={
            "completed_at": stmt.excluded.completed_at,
            "status": stmt.excluded.status,
            "result_json": stmt.excluded.result_json,
            "severity": stmt.excluded.severity,
            "text_preview": stmt.excluded.text_preview,
            "llm_provider": stmt.excluded.llm_provider,
            "llm_model": stmt.excluded.llm_model,
            "total_calls": stmt.excluded.total_calls,
            "total_tokens": stmt.excluded.total_tokens,
        },
    )
    with engine.begin() as conn:
        conn.execute(stmt)


def update_status(sim_id: str, status: str) -> None:
    """Update only the status column (no-op if the row doesn't exist yet).

    Used by pause/resume/stop so a reconnecting client sees the durable
    desired state without clobbering an existing result.
    """
    with engine.begin() as conn:
        conn.execute(
            sa.update(simulations).where(simulations.c.id == sim_id).values(status=status)
        )


def delete_simulation(sim_id: str) -> None:
    with engine.begin() as conn:
        conn.execute(sa.delete(simulations).where(simulations.c.id == sim_id))


# ── Reports (Vulnerability Scans + War Rooms) ──────────────────────────────────

def save_report(
    report_id: str,
    kind: str,
    status: str,
    *,
    target_id: str | None = None,
    target_name: str | None = None,
    title: str | None = None,
    headline: str | None = None,
    depth: str | None = None,
    request: dict | None = None,
    report_data: dict | None = None,
    created_at: float | None = None,
) -> None:
    """Upsert an aggregate report (idempotent on id)."""
    completed_at = time.time() if status in ("complete", "error") else None
    stmt = sqlite_insert(reports).values(
        id=report_id,
        kind=kind,
        created_at=created_at or time.time(),
        completed_at=completed_at,
        status=status,
        target_id=target_id,
        target_name=target_name,
        title=(title or "")[:200] or None,
        headline=(headline or "")[:200] or None,
        depth=depth,
        request_json=json.dumps(request) if request is not None else None,
        report_json=json.dumps(report_data) if report_data is not None else None,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=["id"],
        set_={
            "status": stmt.excluded.status,
            "completed_at": stmt.excluded.completed_at,
            "title": stmt.excluded.title,
            "headline": stmt.excluded.headline,
            "report_json": stmt.excluded.report_json,
        },
    )
    with engine.begin() as conn:
        conn.execute(stmt)


def get_report(report_id: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(reports).where(reports.c.id == report_id)
        ).mappings().first()
    return _report_row_to_dict(dict(row), include_full=True) if row else None


def list_reports(
    kind: str | None = None,
    status: str | None = None,
    search: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    stmt = (
        sa.select(reports)
        .where(*_build_report_where(kind, status, search))
        .order_by(reports.c.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    return [_report_row_to_dict(dict(r)) for r in rows]


def count_reports(kind: str | None = None, status: str | None = None, search: str | None = None) -> int:
    stmt = sa.select(sa.func.count()).select_from(reports).where(
        *_build_report_where(kind, status, search)
    )
    with engine.connect() as conn:
        return conn.execute(stmt).scalar() or 0


def delete_report(report_id: str) -> None:
    with engine.begin() as conn:
        conn.execute(sa.delete(reports).where(reports.c.id == report_id))


def list_vuln_scan_simulations() -> list[dict]:
    """All persisted ``_vuln_scan`` child sims (oldest first), for backfilling
    aggregate exposure reports. Filters in Python on the stimulus flag."""
    with engine.connect() as conn:
        rows = conn.execute(
            sa.select(simulations).order_by(simulations.c.created_at.asc())
        ).mappings().all()
    out: list[dict] = []
    for r in rows:
        d = _row_to_dict(dict(r))
        if (d.get("stimulus") or {}).get("_vuln_scan"):
            out.append(d)
    return out


def _build_report_where(kind: str | None, status: str | None, search: str | None) -> list[Any]:
    clauses: list[Any] = []
    if kind:
        clauses.append(reports.c.kind == kind)
    if status:
        clauses.append(reports.c.status == status)
    if search:
        clauses.append(
            sa.or_(
                reports.c.title.like(f"%{search}%"),
                reports.c.target_name.like(f"%{search}%"),
            )
        )
    return clauses


def _report_row_to_dict(d: dict, include_full: bool = False) -> dict:
    out = {
        "id": d["id"],
        "kind": d["kind"],
        "created_at": d["created_at"],
        "completed_at": d["completed_at"],
        "status": d["status"],
        "target_id": d["target_id"],
        "target_name": d["target_name"],
        "title": d["title"],
        "headline": d["headline"],
        "depth": d["depth"],
    }
    if include_full:
        report_raw = d.get("report_json")
        request_raw = d.get("request_json")
        request = json.loads(request_raw) if request_raw else None
        report_body = json.loads(report_raw) if report_raw else None
        out["report"] = attach_provenance(report_body, request or {}, d["created_at"])
        out["request"] = request
    return out


# ── Reads ─────────────────────────────────────────────────────────────────────

def get_simulation(sim_id: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(simulations).where(simulations.c.id == sim_id)
        ).mappings().first()
    return _row_to_dict(dict(row)) if row else None


def list_simulations(
    severity: str | None = None,
    entity: str | None = None,
    ts_from: float | None = None,
    ts_to: float | None = None,
    search: str | None = None,
    perspective: str | None = None,
    status: str | None = None,
    scope: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[dict]:
    stmt = (
        sa.select(simulations)
        .where(*_build_where(severity, entity, ts_from, ts_to, search, perspective, status, scope))
        .order_by(simulations.c.created_at.desc())
        .limit(limit)
        .offset(offset)
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt).mappings().all()
    return [_row_to_dict(dict(r)) for r in rows]


def count_simulations(
    severity: str | None = None,
    entity: str | None = None,
    ts_from: float | None = None,
    ts_to: float | None = None,
    search: str | None = None,
    perspective: str | None = None,
    status: str | None = None,
    scope: str | None = None,
) -> int:
    stmt = sa.select(sa.func.count()).select_from(simulations).where(
        *_build_where(severity, entity, ts_from, ts_to, search, perspective, status, scope)
    )
    with engine.connect() as conn:
        return conn.execute(stmt).scalar() or 0


# ── Internals ─────────────────────────────────────────────────────────────────

def _build_where(
    severity: str | None,
    entity: str | None,
    ts_from: float | None,
    ts_to: float | None,
    search: str | None,
    perspective: str | None,
    status: str | None = None,
    scope: str | None = None,
) -> list[Any]:
    clauses: list[Any] = []
    if severity:
        clauses.append(simulations.c.severity == severity)
    if entity:
        clauses.append(simulations.c.issuing_entity == entity)
    if ts_from is not None:
        clauses.append(simulations.c.created_at >= ts_from)
    if ts_to is not None:
        clauses.append(simulations.c.created_at <= ts_to)
    if search:
        clauses.append(simulations.c.text_preview.like(f"%{search}%"))
    if perspective:
        clauses.append(simulations.c.perspective == perspective)
    if status:
        clauses.append(simulations.c.status == status)
    if scope:
        clauses.append(simulations.c.scope == scope)
    return clauses


def _row_to_dict(d: dict) -> dict:
    stimulus = json.loads(d.pop("stimulus_json", "{}"))
    result_raw = d.pop("result_json", None)
    result = json.loads(result_raw) if result_raw else None
    result = attach_provenance(result, stimulus, d["created_at"])
    return {
        "id": d["id"],
        "parent_sim_id": d["parent_sim_id"],
        "status": d["status"],
        "stimulus": stimulus,
        "result": result,
        "created_at": d["created_at"],
        "completed_at": d["completed_at"],
        "severity": d["severity"],
        "issuing_entity": d["issuing_entity"],
        "scope": d["scope"],
        "depth": d["depth"],
        "perspective": d["perspective"],
        "text_preview": d["text_preview"],
        "lens_of": stimulus.get("_lens_of"),
        "llm_provider": d.get("llm_provider"),
        "llm_model": d.get("llm_model"),
        "total_calls": d.get("total_calls"),
        "total_tokens": d.get("total_tokens"),
    }
