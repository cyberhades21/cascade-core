"""
Vulnerability-scan worker + in-memory registry (broker-free, mirrors the sim
worker pattern in ``cascade.api.worker`` / ``sim_service``).

A scan is *N full simulations* against one subject, so it gets its own daemon
thread and a small in-memory job registry. The individual attack simulations it
runs are persisted to the durable store by ``run_scan`` (tagged ``_vuln_scan``);
the aggregated exposure report lives in ``scans[scan_id]["report"]`` for polling.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid

# scan_id → {id, subject_id, status, depth, n, scenario_context, progress, report, error, created_at}
scans: dict[str, dict] = {}


def submit(subject_id: str, depth: str = "FAST", n: int = 5, scenario_context: str = "",
           exclude_types: list[str] | None = None, custom_tiers: list[float] | None = None) -> str:
    """Schedule a vulnerability scan in its own daemon thread. Returns the scan id."""
    scan_id = f"SCAN-{uuid.uuid4().hex[:8].upper()}"
    scans[scan_id] = {
        "id": scan_id,
        "subject_id": subject_id,
        "status": "queued",
        "depth": depth,
        "custom_tiers": custom_tiers,
        "n": n,
        "scenario_context": scenario_context,
        "exclude_types": list(exclude_types or []),
        "progress": {"i": 0, "n": n, "attack": ""},
        "completed_runs": [],
        "report": None,
        "error": None,
        "created_at": time.time(),
    }
    threading.Thread(
        target=_run_job, args=(scan_id,), daemon=True, name=f"vulnscan-{scan_id}"
    ).start()
    return scan_id


def _run_job(scan_id: str) -> None:
    from cascade.analysis.vulnerability_scan import run_scan

    rec = scans[scan_id]
    rec["status"] = "running"

    def _progress(p: dict) -> None:
        rec["progress"] = p

    def _run_complete(summary: dict) -> None:
        rec["completed_runs"].append(summary)

    try:
        from cascade.api.db import store as _store

        report = run_scan(
            rec["subject_id"],
            depth=rec["depth"],
            custom_tiers=rec.get("custom_tiers"),
            n=rec["n"],
            scenario_context=rec["scenario_context"],
            exclude_types=rec.get("exclude_types"),
            persist=_store.save_simulation,
            on_progress=_progress,
            on_run_complete=_run_complete,
        )
        rec.update({"status": "complete", "report": report})
        _persist(rec, report)
    except Exception as exc:  # pragma: no cover - defensive
        traceback.print_exc()
        rec.update({"status": "error", "error": str(exc)})
        _persist(rec, None)


def _persist(rec: dict, report: dict | None) -> None:
    """Save the rolled-up exposure report to the durable store so it survives a
    restart and shows in History. Never let a persistence failure crash the job."""
    try:
        from cascade.api.db import store

        target_name = (report or {}).get("subject_name") or rec["subject_id"]
        if report:
            title = f"{report.get('n_attacks', 0)} attacks · {target_name}"
            headline = f"{report.get('max_exposure', 0)}/100 max exposure"
        else:
            title = f"Scan · {target_name}"
            headline = "scan failed"
        store.save_report(
            rec["id"],
            kind="vulnerability",
            status=rec["status"],
            target_id=rec["subject_id"],
            target_name=target_name,
            title=title,
            headline=headline,
            depth=rec.get("depth"),
            request={
                "subject_id": rec["subject_id"],
                "depth": rec.get("depth"),
                "custom_tiers": rec.get("custom_tiers"),
                "n_attacks": rec.get("n"),
                "scenario_context": rec.get("scenario_context"),
                "exclude_types": rec.get("exclude_types", []),
            },
            report_data=report,
            created_at=rec.get("created_at"),
        )
    except Exception:  # pragma: no cover - defensive
        traceback.print_exc()
