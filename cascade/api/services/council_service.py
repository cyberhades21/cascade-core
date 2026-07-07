"""
Council worker + in-memory registry (broker-free, mirrors ``war_room_service``).

A Council run is a small panel of LLM judgments (no engine cascade), so it gets
its own daemon thread and an in-memory job registry. The rolled-up report lives
in ``councils[council_id]["report"]`` for polling and is persisted to the durable
``reports`` table (``kind="council"``) so it survives a restart and shows in History.
"""

from __future__ import annotations

import threading
import time
import traceback
import uuid

# council_id → {id, policy, kind, roster_id, mode, scenario_context, status,
#               progress, completed_judgments, report, error, created_at}
councils: dict[str, dict] = {}


def _fmt_tokens(n: int) -> str:
    """Compact token count for the History headline: 1600 → "1.6K", 1.3M → "1.3M"."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def submit(
    policy: str,
    kind: str = "policy",
    roster_id: str = "analytical",
    mode: str = "RIGOROUS",
    scenario_context: str = "",
    plenary: bool = False,
) -> str:
    """Schedule a council run in its own daemon thread. Returns the council id.

    ``plenary=True`` runs the Full Bench — every roster independently + a
    meta-chairman reconciliation — instead of a single roster.
    """
    council_id = f"COUNCIL-{uuid.uuid4().hex[:8].upper()}"
    label = "Convening the Full Bench…" if plenary else "Convening the council…"
    councils[council_id] = {
        "id": council_id,
        "policy": policy,
        "kind": kind,
        "roster_id": roster_id,
        "mode": mode,
        "scenario_context": scenario_context,
        "plenary": plenary,
        "status": "queued",
        "progress": {"stage": "queued", "label": label},
        "completed_judgments": [],
        "report": None,
        "error": None,
        "created_at": time.time(),
    }
    threading.Thread(
        target=_run_job, args=(council_id,), daemon=True, name=f"council-{council_id}"
    ).start()
    return council_id


def _run_job(council_id: str) -> None:
    from cascade.council.council import run_council, run_plenary
    from cascade.vertical.context import get_vertical

    ctx = get_vertical()
    rec = councils[council_id]
    rec["status"] = "running"

    def _progress(p: dict) -> None:
        rec["progress"] = p

    def _judge_complete(j: dict) -> None:
        rec["completed_judgments"].append(j)

    try:
        if rec.get("plenary"):
            report = run_plenary(
                rec["policy"],
                kind=rec["kind"],
                mode=rec["mode"],
                scenario_context=rec["scenario_context"],
                on_progress=_progress,
                on_judge_complete=_judge_complete,
                ctx=ctx,
            )
        else:
            report = run_council(
                rec["policy"],
                kind=rec["kind"],
                roster_id=rec["roster_id"],
                mode=rec["mode"],
                scenario_context=rec["scenario_context"],
                on_progress=_progress,
                on_judge_complete=_judge_complete,
                ctx=ctx,
            )
        # Keep the registry id authoritative (the report self-assigns a uuid id).
        report["council_id"] = council_id
        # Grounded voice layer — plain-speech bottom line + human reads of the
        # verdict/score, built from the assembled report. Council pure helpers stay
        # untouched; this runs in the worker so both UI and PDF inherit it. Its one
        # LLM call lands outside run_council's tracked scope, so meter it here.
        from cascade.llm import cost_tracker
        voice_summary: dict | None = None
        try:
            from cascade.engine.voice import build_voice_council
            with cost_tracker.track_usage() as voice_log:
                report["voice"] = build_voice_council(report, ctx=ctx)
            voice_summary = cost_tracker.summarise(voice_log)
        except Exception:
            report["voice"] = {}
        # Post-panel fact-check — verify the judges' load-bearing factual claims
        # against the web and attach SUPPORTED/CONTESTED/UNVERIFIABLE + sources.
        # Runs once per council/plenary and never raises (returns a safe block).
        # It self-reports its own llm_usage summary, which we fold in below.
        _progress({"stage": "fact_check", "label": "Fact-checking the panel's claims…"})
        try:
            from cascade.council.fact_check import build_fact_check_council
            report["fact_check"] = build_fact_check_council(report)
        except Exception:
            report["fact_check"] = None
        # Token tracker — fold the post-panel voice + fact-check calls into the
        # council's usage so the report's llm_usage reflects the whole run, not
        # just the panel. The three scopes are disjoint, so summing never
        # double-counts. Never let a metering hiccup fail the job.
        try:
            from cascade.council.council import _merge_summaries
            parts = [(report.get("llm_usage") or {}).get("summary") or {}]
            if voice_summary:
                parts.append(voice_summary)
            fc_summary = ((report.get("fact_check") or {}).get("llm_usage") or {}).get("summary")
            if fc_summary:
                parts.append(fc_summary)
            report["llm_usage"] = {"summary": _merge_summaries(parts)}
        except Exception:
            traceback.print_exc()
        rec.update({"status": "complete", "report": report})
        _persist(rec, report)
    except Exception as exc:  # pragma: no cover - defensive
        traceback.print_exc()
        rec.update({"status": "error", "error": str(exc)})
        _persist(rec, None)


def _persist(rec: dict, report: dict | None) -> None:
    """Save the rolled-up council report to the durable store. Never let a
    persistence failure crash the job."""
    try:
        from cascade.api.db import store
        from cascade.agents.judge import roster_label
        from cascade.vertical.context import get_vertical

        if report:
            verdict = report.get("consensus_verdict", "")
            score = report.get("soundness_score", 0)
            headline = f"{verdict} · {score}/100"
            # Surface the run's token spend in the History list so it's visible
            # without opening each council.
            summary = (report.get("llm_usage") or {}).get("summary") or {}
            tokens = int(summary.get("total_tokens", 0) or 0)
            if tokens:
                headline += f" · {_fmt_tokens(tokens)} tok"
        else:
            headline = "council failed"
        target_name = "Full Bench (all rosters)" if rec.get("plenary") else roster_label(get_vertical().judges_path, rec["roster_id"])
        store.save_report(
            rec["id"],
            kind="council",
            status=rec["status"],
            target_id=rec["roster_id"],
            target_name=target_name,
            title=rec.get("policy", "")[:200],
            headline=headline,
            depth=rec.get("mode"),
            request={
                "policy": rec.get("policy"),
                "kind": rec.get("kind"),
                "roster_id": rec.get("roster_id"),
                "mode": rec.get("mode"),
                "scenario_context": rec.get("scenario_context"),
            },
            report_data=report,
            created_at=rec.get("created_at"),
        )
    except Exception:  # pragma: no cover - defensive
        traceback.print_exc()
