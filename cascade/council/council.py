"""
Council — a rigorous expert-panel judgment of a single policy or statement.

Unlike the cascade / Vulnerability Scan / War Room (which *simulate how the
population or rivals react* — they are predictive), the Council renders an
*advisory expert judgment of the proposal itself*: is it sound, what breaks it,
score it, and here is the redline to fix it. It runs BEFORE and far cheaper than
a full cascade (~8–15 LLM calls vs. ~200 agents), so the workflow is: council a
draft → fix the redline → cascade the survivor. It does NOT call the engine.

Method (Karpathy's "LLM Council"): a roster of judges each (1) judges the
proposal independently, then (2 — RIGOROUS mode only) reviews the others'
*anonymised* verdicts and revises, then (3) a chairman synthesises a consensus
verdict + soundness score + strongest dissent + ranked redline.

The judges come from ``cascade/agents/judge.py`` (three selectable rosters),
deliberately separate from the simulation actors. The pure helpers
(``consensus_verdict``, ``score_dispersion``, ``confidence_band``,
``aggregate_council``) are the testable heart — no LLM, no store. The orchestrator
``run_council`` mirrors ``vulnerability_scan.run_scan``: impure, costs tokens,
with a deterministic fallback on every LLM failure.

Pitch hook: "Seven specialists pressure-tested your policy and told you exactly
what to fix — before it ever hit the real world."
"""

from __future__ import annotations

import statistics
import uuid

# Verdict ranking: higher = more cautious. Used for deterministic tie-breaks so a
# split panel resolves toward the safer call rather than a coin-flip.
_VERDICT_RANK = {"APPROVE": 0, "REVISE": 1, "KILL": 2}
_VALID_VERDICTS = set(_VERDICT_RANK)

MODES = ("QUICK", "RIGOROUS")

# Sentinel roster id for a plenary (Full Bench) run — all rosters + a meta-chairman.
PLENARY_ID = "__plenary__"


def normalise_mode(mode: str | None) -> str:
    m = str(mode or "RIGOROUS").strip().upper()
    return m if m in MODES else "RIGOROUS"


# ── Pure board maths (no LLM / store) ─────────────────────────────────────────


def _coerce_score(value, default: float = 50.0) -> float:
    """Clamp an LLM-supplied score into 0..100; fall back to ``default`` on garbage."""
    try:
        return max(0.0, min(100.0, float(value)))
    except (TypeError, ValueError):
        return default


def _coerce_verdict(value, default: str = "REVISE") -> str:
    v = str(value or "").strip().upper()
    return v if v in _VALID_VERDICTS else default


def score_dispersion(scores: list[float]) -> float:
    """Population standard deviation of the judges' scores. 0 = unanimous."""
    clean = [float(s) for s in scores if s is not None]
    if len(clean) < 2:
        return 0.0
    return round(statistics.pstdev(clean), 1)


def confidence_band(dispersion: float) -> str:
    """Map score dispersion to a confidence label. Tight spread = HIGH confidence."""
    if dispersion <= 10.0:
        return "HIGH"
    if dispersion <= 20.0:
        return "MEDIUM"
    return "LOW"


def verdict_tally(verdicts: list[str]) -> dict[str, int]:
    out = {"APPROVE": 0, "REVISE": 0, "KILL": 0}
    for v in verdicts:
        out[_coerce_verdict(v)] += 1
    return out


def consensus_verdict(verdicts: list[str]) -> str:
    """Modal verdict over the panel; ties broken toward the *more cautious* call.

    APPROVE only wins on a clear plurality; an even split between REVISE and KILL
    resolves to KILL, and between APPROVE and REVISE resolves to REVISE.
    """
    tally: dict[str, int] = {}
    for v in verdicts:
        cv = _coerce_verdict(v)
        tally[cv] = tally.get(cv, 0) + 1
    if not tally:
        return "REVISE"
    top = max(tally.values())
    leaders = [v for v, c in tally.items() if c == top]
    return max(leaders, key=lambda v: _VERDICT_RANK[v])


def _deterministic_synthesis(policy: str, judgments: list[dict], tally: dict, score: float) -> dict:
    """Fallback chairman synthesis built purely from the panel — used when the
    LLM chairman call fails, so a council always returns a usable verdict."""
    verdict = consensus_verdict([j.get("verdict") for j in judgments])
    by_score = sorted(judgments, key=lambda j: _coerce_score(j.get("score")))
    harshest = by_score[0] if by_score else {}
    dissent = harshest.get("key_risk") or (
        (harshest.get("fatal_flaws") or ["No fatal flaw recorded."])[0]
    )
    redline = []
    for j in by_score:  # worst-rated fixes first
        fix = (j.get("fix") or "").strip()
        if fix:
            redline.append({
                "fix": fix,
                "rationale": (j.get("key_risk") or "").strip(),
                "raised_by": j.get("judge_name", j.get("judge_id", "")),
            })
    return {
        "consensus_verdict": verdict,
        "soundness_score": round(score, 1),
        "headline": (
            f"Panel returns {verdict} at {round(score)}/100 "
            f"({tally['APPROVE']} approve / {tally['REVISE']} revise / {tally['KILL']} kill)."
        ),
        "strongest_dissent": dissent,
        "redline": redline[:6],
        "_synthesis": "deterministic_fallback",
    }


def aggregate_council(
    policy: str,
    judgments: list[dict],
    chairman: dict | None = None,
    *,
    panel_size: int | None = None,
    roster_id: str = "",
    roster_label: str = "",
    mode: str = "RIGOROUS",
) -> dict:
    """Assemble the council report from per-judge judgments + the chairman synthesis.

    ``judgments`` carry at least ``judge_id``, ``judge_name``, ``verdict``,
    ``score`` (post-review), and the qualitative fields. Pure — no LLM/store — so it
    is unit-testable. A missing/invalid chairman block is rebuilt deterministically.
    """
    scores = [_coerce_score(j.get("score")) for j in judgments]
    verdicts = [_coerce_verdict(j.get("verdict")) for j in judgments]
    mean_score = round(sum(scores) / len(scores), 1) if scores else 0.0
    dispersion = score_dispersion(scores)
    tally = verdict_tally(verdicts)

    if not chairman or not isinstance(chairman, dict) or not chairman.get("consensus_verdict"):
        chairman = _deterministic_synthesis(policy, judgments, tally, mean_score)
    else:
        chairman = dict(chairman)
        chairman["consensus_verdict"] = _coerce_verdict(chairman.get("consensus_verdict"))
        chairman["soundness_score"] = _coerce_score(chairman.get("soundness_score"), mean_score)
        chairman.setdefault("redline", [])

    panel_verdict = consensus_verdict(verdicts)

    return {
        "policy": policy,
        "roster_id": roster_id,
        "roster_label": roster_label,
        "mode": normalise_mode(mode),
        "panel_size": panel_size if panel_size is not None else len(judgments),
        "judgments": judgments,
        "mean_score": mean_score,
        "soundness_score": chairman.get("soundness_score", mean_score),
        "score_dispersion": dispersion,
        "confidence": confidence_band(dispersion),
        "verdict_tally": tally,
        "panel_verdict": panel_verdict,
        "consensus_verdict": chairman.get("consensus_verdict", panel_verdict),
        "chairman_disagrees_with_panel": chairman.get("consensus_verdict") != panel_verdict,
        "headline": chairman.get("headline", ""),
        "strongest_dissent": chairman.get("strongest_dissent", ""),
        "redline": chairman.get("redline", []),
        "synthesis_mode": chairman.get("_synthesis", "chairman"),
        "note": (
            "Advisory pre-mortem judgment of the proposal itself (not a population "
            "simulation). Each judge scored its own axis"
            + (", reviewed the others blind, then revised" if normalise_mode(mode) == "RIGOROUS" else "")
            + ". Low dispersion = the panel agrees; high = a genuinely contested call."
        ),
    }


# ── Prompt builders ───────────────────────────────────────────────────────────


def _context_block(scenario_context: str) -> str:
    return f"\nCURRENT CONTEXT:\n{scenario_context}\n" if scenario_context else ""


def _judgment_prompt(judge, policy: str, kind: str, scenario_context: str) -> str:
    return (
        f"{judge.mandate}\n"
        f"{_context_block(scenario_context)}"
        f"\nThe {kind} you must judge, strictly through your lens ({judge.axis}):\n"
        f'  "{policy}"\n'
        "\nJudge it ONLY on your axis. Be specific and concrete to THIS proposal — name real "
        "actors, groups, numbers, or institutions where relevant; no generic filler.\n"
        "Respond ONLY with a JSON object with EXACTLY these keys:\n"
        '  "verdict": one of "APPROVE" | "REVISE" | "KILL",\n'
        '  "score": integer 0-100 (soundness on YOUR axis; 0 = catastrophic, 100 = flawless),\n'
        '  "strengths": array of 1-3 short strings (what genuinely works on your axis),\n'
        '  "fatal_flaws": array of 0-3 short strings (what breaks it on your axis; [] if none),\n'
        '  "key_risk": one sentence — the single biggest risk you see,\n'
        '  "fix": one sentence — the single most important change you would demand.\n'
        "No text outside the JSON object."
    )


def _peer_review_prompt(judge, policy: str, own: dict, others: list[dict]) -> str:
    panel_lines = []
    for o in others:
        flaws = "; ".join(o.get("fatal_flaws") or []) or "none stated"
        panel_lines.append(
            f"  {o['label']} (verdict {o.get('verdict','?')}, score {o.get('score','?')}): "
            f"key risk — {o.get('key_risk','')}. Flaws — {flaws}."
        )
    panel_text = "\n".join(panel_lines) or "  (no other judges)"
    return (
        f"{judge.mandate}\n"
        f'\nYou are reviewing a panel that judged this proposal:\n  "{policy}"\n'
        f"\nYour own first-round verdict was {own.get('verdict','?')} at {own.get('score','?')}/100 "
        f"(your key risk: {own.get('key_risk','')}).\n"
        "\nThe OTHER judges said (anonymised):\n"
        f"{panel_text}\n"
        "\nNow reconsider. You may hold or change your score. Respond ONLY with a JSON object:\n"
        '  "revised_score": integer 0-100 (your score after reading the others),\n'
        '  "revised_verdict": one of "APPROVE" | "REVISE" | "KILL",\n'
        '  "strongest_objection": one sentence — the best point another judge made that you '
        "had under-weighted (or 'none' if the panel changed nothing),\n"
        '  "most_overrated_concern": one sentence — a concern on the panel you think is overblown.\n'
        "No text outside the JSON object."
    )


def _chairman_prompt(policy: str, kind: str, judgments: list[dict]) -> str:
    blocks = []
    for j in judgments:
        flaws = "; ".join(j.get("fatal_flaws") or []) or "none"
        obj = j.get("strongest_objection", "")
        blocks.append(
            f"- {j.get('judge_name','?')} ({j.get('axis','')}): verdict {j.get('verdict','?')}, "
            f"score {j.get('score','?')}/100. Fix demanded: {j.get('fix','')}. "
            f"Flaws: {flaws}." + (f" On review, conceded: {obj}." if obj and obj.lower() != "none" else "")
        )
    panel_text = "\n".join(blocks)
    return (
        "You are the chairman of an expert review panel that judged a "
        f"{kind}. Each specialist judged one axis"
        " (and may have reviewed the others and revised). Synthesise their judgments into one "
        "decision a decision-maker can act on — do not re-judge from scratch. Weigh a fatal flaw "
        "on any single axis heavily: a proposal brilliant on six axes and fatally broken on one is "
        "still a KILL.\n"
        f'\nPROPOSAL:\n  "{policy}"\n'
        "\nPANEL JUDGMENTS:\n"
        f"{panel_text}\n"
        "\nRespond ONLY with a JSON object with EXACTLY these keys:\n"
        '  "consensus_verdict": one of "APPROVE" | "REVISE" | "KILL",\n'
        '  "soundness_score": integer 0-100 (overall, weighing fatal flaws heavily),\n'
        '  "headline": one sentence verdict a decision-maker would read first,\n'
        '  "strongest_dissent": one sentence — the most serious objection, even if outvoted, '
        "that the author must answer,\n"
        '  "redline": array of up to 6 objects, each {"fix": str, "rationale": str, '
        '"raised_by": str}, ranked most-critical first — the concrete changes required.\n'
        "No text outside the JSON object."
    )


# ── LLM stages (impure; each has a deterministic fallback) ────────────────────


def _judge_one(judge, policy: str, kind: str, scenario_context: str) -> dict:
    """Stage 1: one judge scores the proposal independently. Falls back to a
    neutral REVISE judgment on any LLM/parse failure so the panel stays whole."""
    from ..llm.provider import get_llm_response
    from ..llm.json_parser import parse_llm_json
    from ..llm import cost_tracker

    base = {
        "judge_id": judge.id, "judge_name": judge.name, "judge_title": judge.title,
        "axis": judge.axis, "bio": judge.bio,
    }
    try:
        with cost_tracker.annotate(phase="council_judge", agent_id=judge.id):
            raw = get_llm_response(
                _judgment_prompt(judge, policy, kind, scenario_context),
                system="You are a rigorous, specific analyst. Respond only with valid JSON.",
                temperature=0.4,
            )
        data = parse_llm_json(raw)
        return {
            **base,
            "verdict": _coerce_verdict(data.get("verdict")),
            "score": _coerce_score(data.get("score")),
            "strengths": list(data.get("strengths") or [])[:3],
            "fatal_flaws": list(data.get("fatal_flaws") or [])[:3],
            "key_risk": str(data.get("key_risk", "")).strip(),
            "fix": str(data.get("fix", "")).strip(),
            "status": "complete",
        }
    except Exception as exc:
        return {
            **base, "verdict": "REVISE", "score": 50.0, "strengths": [], "fatal_flaws": [],
            "key_risk": "", "fix": "", "status": "error", "error": str(exc),
        }


def _peer_review_one(judge, policy: str, own: dict, others: list[dict]) -> dict:
    """Stage 2: one judge revises after seeing the anonymised others. On failure,
    the revised score/verdict default to the first-round values."""
    from ..llm.provider import get_llm_response
    from ..llm.json_parser import parse_llm_json
    from ..llm import cost_tracker

    try:
        with cost_tracker.annotate(phase="council_review", agent_id=judge.id):
            raw = get_llm_response(
                _peer_review_prompt(judge, policy, own, others),
                system="You are a fair-minded reviewer updating your own verdict. Respond only with valid JSON.",
                temperature=0.3,
            )
        data = parse_llm_json(raw)
        return {
            "revised_score": _coerce_score(data.get("revised_score"), own.get("score", 50.0)),
            "revised_verdict": _coerce_verdict(data.get("revised_verdict"), own.get("verdict", "REVISE")),
            "strongest_objection": str(data.get("strongest_objection", "")).strip(),
            "most_overrated_concern": str(data.get("most_overrated_concern", "")).strip(),
        }
    except Exception:
        return {
            "revised_score": own.get("score", 50.0),
            "revised_verdict": own.get("verdict", "REVISE"),
            "strongest_objection": "",
            "most_overrated_concern": "",
        }


def _chairman_synthesis(policy: str, kind: str, judgments: list[dict], chair_model: str | None) -> dict | None:
    """Stage 3: one chairman call. Returns None on failure so the aggregator's
    deterministic synthesis takes over."""
    from ..llm.provider import get_llm_response
    from ..llm.json_parser import parse_llm_json
    from ..llm import cost_tracker

    try:
        with cost_tracker.annotate(phase="council_chair", agent_id="chairman"):
            raw = get_llm_response(
                _chairman_prompt(policy, kind, judgments),
                system="You are the panel chairman. Respond only with valid JSON.",
                temperature=0.2,
                model=chair_model,
            )
        return parse_llm_json(raw)
    except Exception:
        return None


# ── Orchestrator (impure — LLM only; the service persists) ────────────────────


def run_council(
    policy: str,
    kind: str = "policy",
    roster_id: str = "analytical",
    mode: str = "RIGOROUS",
    scenario_context: str = "",
    chair_model: str | None = None,
    on_progress=None,
    on_judge_complete=None,
    ctx=None,
) -> dict:
    """Convene a roster on a single ``policy``/statement and return the report.

    COSTS TOKENS — RIGOROUS ≈ 2N+1 calls (judge + peer review + chairman); QUICK ≈
    N+1 (no peer review). ``kind`` ("policy" | "statement" | …) only phrases the
    prompt. ``on_judge_complete(judgment)`` fires after each judge's first-round
    judgment so the UI can render the panel live. Every stage degrades gracefully:
    a council always returns a usable verdict.

    ``ctx`` is the active VerticalContext (rosters come from its judges file);
    None resolves via CASCADE_VERTICAL_DIR.
    """
    import os
    from ..agents.judge import load_roster, roster_label as _roster_label
    from ..llm import cost_tracker
    from ..vertical.context import get_vertical

    ctx = ctx or get_vertical()
    mode = normalise_mode(mode)
    chair_model = chair_model or os.getenv("CASCADE_COUNCIL_CHAIR_MODEL") or None
    panel = load_roster(ctx.judges_path, roster_id)
    label = _roster_label(ctx.judges_path, roster_id)

    with cost_tracker.track_usage() as usage_log:
        # ── Stage 1: independent judgments ────────────────────────────────────
        judgments: list[dict] = []
        for i, judge in enumerate(panel):
            if on_progress:
                on_progress({"stage": "judge", "i": i, "n": len(panel), "mode": mode,
                             "judge": judge.name, "label": f"{judge.name} is judging…"})
            j = _judge_one(judge, policy, kind, scenario_context)
            judgments.append(j)
            if on_judge_complete:
                on_judge_complete(j)

        # ── Stage 2: blind peer review (RIGOROUS only) ────────────────────────
        if mode == "RIGOROUS":
            labels = {j["judge_id"]: f"Judge {chr(65 + i)}" for i, j in enumerate(judgments)}
            for i, judge in enumerate(panel):
                own = judgments[i]
                if own.get("status") == "error":
                    own["revised_score"] = own["score"]
                    own["revised_verdict"] = own["verdict"]
                    continue
                others = [
                    {**{k: o.get(k) for k in ("verdict", "score", "key_risk", "fatal_flaws")},
                     "label": labels[o["judge_id"]]}
                    for o in judgments if o["judge_id"] != judge.id
                ]
                if on_progress:
                    on_progress({"stage": "review", "i": i, "n": len(panel), "mode": mode,
                                 "judge": judge.name, "label": f"{judge.name} is reviewing the panel…"})
                own.update(_peer_review_one(judge, policy, own, others))

        # Post-review (revised) score/verdict feed the board maths.
        for j in judgments:
            j["score"] = _coerce_score(j.get("revised_score", j.get("score")))
            j["verdict"] = _coerce_verdict(j.get("revised_verdict", j.get("verdict")))

        # ── Stage 3: chairman synthesis ───────────────────────────────────────
        if on_progress:
            on_progress({"stage": "chair", "i": len(panel), "n": len(panel), "mode": mode,
                         "label": "Chairman is synthesising the verdict…"})
        chairman = _chairman_synthesis(policy, kind, judgments, chair_model)

    report = aggregate_council(
        policy, judgments, chairman,
        panel_size=len(panel), roster_id=roster_id, roster_label=label, mode=mode,
    )
    report["council_id"] = f"COUNCIL-{uuid.uuid4().hex[:8].upper()}"
    report["kind"] = kind
    report["scenario_context"] = scenario_context
    report["llm_usage"] = {"summary": cost_tracker.summarise(usage_log)}
    return report


# ── Plenary (Full Bench): chain all rosters + a meta-chairman ──────────────────
#
# Run every roster INDEPENDENTLY (preserving the panel independence that makes a
# council worth more than one prompt), then a meta-chairman reconciles the roster
# verdicts into one super-verdict + a cross-bench disagreement readout. The signal
# is precisely where the three epistemics diverge.


def _agreement_label(roster_verdicts: list[str]) -> str:
    distinct = {_coerce_verdict(v) for v in roster_verdicts}
    if len(distinct) <= 1:
        return "UNANIMOUS"
    if len(distinct) == 2:
        return "SPLIT"
    return "DIVIDED"


def _merge_summaries(summaries: list[dict]) -> dict:
    """Sum the top-line cost/token fields *and* the per-provider/model/phase
    buckets across several ``llm_usage`` summaries.

    Used to roll a plenary's per-roster summaries into one, and to fold the
    post-panel voice + fact-check calls into the council's grand total — so the
    token tracker reflects the whole run, not just the panel. Inputs are disjoint
    ``track_usage`` scopes, so summing never double-counts. Falsy/empty summaries
    are skipped, keeping the merge robust when a layer is disabled."""
    keys = ("calls", "successful_calls", "failed_calls", "prompt_tokens",
            "completion_tokens", "total_tokens", "total_latency_ms")
    bucket_names = ("by_provider", "by_model", "by_phase")
    out = {k: 0 for k in keys}
    cost = 0.0
    buckets: dict[str, dict] = {name: {} for name in bucket_names}
    for s in summaries:
        if not s:
            continue
        for k in keys:
            out[k] += int(s.get(k, 0) or 0)
        cost += float(s.get("cost_usd", 0.0) or 0.0)
        for name in bucket_names:
            for key, row in (s.get(name) or {}).items():
                acc = buckets[name].setdefault(key, {
                    "calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                    "total_tokens": 0, "cost_usd": 0.0, "latency_ms": 0,
                })
                for f in ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "latency_ms"):
                    acc[f] += int(row.get(f, 0) or 0)
                acc["cost_usd"] = round(acc["cost_usd"] + float(row.get("cost_usd", 0.0) or 0.0), 6)
    out["cost_usd"] = round(cost, 6)
    out["avg_latency_ms"] = int(out["total_latency_ms"] / out["calls"]) if out["calls"] else 0
    out.update(buckets)
    return out


def aggregate_plenary(policy: str, reports: list[dict], meta: dict | None = None,
                      *, mode: str = "RIGOROUS", kind: str = "policy") -> dict:
    """Reconcile per-roster council reports into one plenary report. Pure — no
    LLM/store. A missing/invalid meta block is rebuilt deterministically from the
    roster verdicts (most-cautious consensus, mean soundness, merged redline)."""
    roster_verdicts = [_coerce_verdict(r.get("consensus_verdict")) for r in reports]
    roster_scores = [_coerce_score(r.get("soundness_score")) for r in reports]
    combined = round(sum(roster_scores) / len(roster_scores), 1) if roster_scores else 0.0
    dispersion = score_dispersion(roster_scores)
    agreement = _agreement_label(roster_verdicts)
    tally = verdict_tally(roster_verdicts)

    breakdown = [{
        "roster_id": r.get("roster_id"),
        "roster_label": r.get("roster_label"),
        "consensus_verdict": _coerce_verdict(r.get("consensus_verdict")),
        "soundness_score": _coerce_score(r.get("soundness_score")),
        "confidence": r.get("confidence", ""),
        "panel_size": r.get("panel_size", 0),
        "strongest_dissent": r.get("strongest_dissent", ""),
    } for r in reports]

    if not meta or not isinstance(meta, dict) or not meta.get("meta_verdict"):
        meta_verdict = consensus_verdict(roster_verdicts)
        # Merge each roster's top redline item, most-cautious bench first.
        order = sorted(reports, key=lambda r: _coerce_score(r.get("soundness_score")))
        unified: list[dict] = []
        for r in order:
            for item in (r.get("redline") or [])[:2]:
                unified.append({**item, "raised_by_bench": r.get("roster_label", "")})
        meta = {
            "meta_verdict": meta_verdict,
            "combined_soundness": combined,
            "headline": (
                f"{agreement} across the bench: {tally['APPROVE']} approve / "
                f"{tally['REVISE']} revise / {tally['KILL']} kill → {meta_verdict} at {round(combined)}/100."
            ),
            "agreement": "" if agreement != "UNANIMOUS" else "All three benches reached the same verdict.",
            "disagreement": "" if agreement == "UNANIMOUS" else (
                "The benches split: " + ", ".join(
                    f"{b['roster_label']} {b['consensus_verdict']}" for b in breakdown)
            ),
            "unified_redline": unified[:6],
            "_synthesis": "deterministic_fallback",
        }
    else:
        meta = dict(meta)
        meta["meta_verdict"] = _coerce_verdict(meta.get("meta_verdict"))
        meta["combined_soundness"] = _coerce_score(meta.get("combined_soundness"), combined)
        meta.setdefault("unified_redline", [])
        meta.setdefault("_synthesis", "meta_chairman")

    # Confidence: unanimous + tight score spread = HIGH; a 3-way split is never HIGH.
    conf = confidence_band(dispersion)
    if agreement == "DIVIDED":
        conf = "LOW"
    elif agreement == "SPLIT" and conf == "HIGH":
        conf = "MEDIUM"

    return {
        "plenary": True,
        "policy": policy,
        "kind": kind,
        "mode": normalise_mode(mode),
        "roster_ids": [r.get("roster_id") for r in reports],
        "panel_size": sum(int(r.get("panel_size", 0)) for r in reports),
        "meta_verdict": meta["meta_verdict"],
        "combined_soundness": meta["combined_soundness"],
        "agreement_label": agreement,
        "score_dispersion": dispersion,
        "confidence": conf,
        "verdict_tally": tally,
        "roster_breakdown": breakdown,
        "headline": meta.get("headline", ""),
        "agreement": meta.get("agreement", ""),
        "disagreement": meta.get("disagreement", ""),
        "unified_redline": meta.get("unified_redline", []),
        "synthesis_mode": meta.get("_synthesis", "meta_chairman"),
        "reports": reports,
        # Aliases so the generic export / History headline / status code treat a
        # plenary like any council report.
        "consensus_verdict": meta["meta_verdict"],
        "soundness_score": meta["combined_soundness"],
        "redline": meta.get("unified_redline", []),
        "strongest_dissent": meta.get("disagreement", "") or meta.get("agreement", ""),
        "roster_label": "Full Bench",
        "roster_id": PLENARY_ID,
        "note": (
            "Plenary (Full Bench): all rosters judged independently, then a meta-chairman "
            "reconciled them. Three different epistemics agreeing is a stronger verdict than "
            "one panel's; where they split tells you which kind of risk dominates."
        ),
    }


def _meta_synthesis_prompt(policy: str, kind: str, reports: list[dict]) -> str:
    blocks = []
    for r in reports:
        rl = "; ".join(
            f"{item.get('fix','')}" for item in (r.get("redline") or [])[:3]
        ) or "none"
        blocks.append(
            f"- {r.get('roster_label','?')}: verdict {r.get('consensus_verdict','?')}, "
            f"soundness {r.get('soundness_score','?')}/100 ({r.get('confidence','?')} confidence). "
            f"Strongest dissent: {r.get('strongest_dissent','')}. Top fixes: {rl}."
        )
    panel_text = "\n".join(blocks)
    bench_labels = ", ".join(str(r.get("roster_label", "?")) for r in reports) or "the benches"
    return (
        f"You are the META-CHAIRMAN over {len(reports)} independent expert benches that each judged the "
        f"same {kind}. The benches use different lenses ({bench_labels}). "
        "Reconcile their verdicts into ONE "
        "decision. Treat agreement across different benches as strong signal, and treat a fatal "
        "verdict (KILL) on any one bench as a serious flag that must be explained, not averaged away.\n"
        f'\nPROPOSAL:\n  "{policy}"\n'
        "\nBENCH VERDICTS:\n"
        f"{panel_text}\n"
        "\nRespond ONLY with a JSON object with EXACTLY these keys:\n"
        '  "meta_verdict": one of "APPROVE" | "REVISE" | "KILL",\n'
        '  "combined_soundness": integer 0-100,\n'
        '  "headline": one sentence a decision-maker reads first,\n'
        '  "agreement": one sentence — what all three benches agree on,\n'
        '  "disagreement": one sentence — where they split and why it matters,\n'
        '  "unified_redline": array of up to 6 objects {"fix": str, "rationale": str, '
        '"raised_by_bench": str}, ranked most-critical first.\n'
        "No text outside the JSON object."
    )


def _meta_synthesis(policy: str, kind: str, reports: list[dict], chair_model: str | None) -> dict | None:
    from ..llm.provider import get_llm_response
    from ..llm.json_parser import parse_llm_json
    from ..llm import cost_tracker

    try:
        with cost_tracker.annotate(phase="council_meta", agent_id="meta_chairman"):
            raw = get_llm_response(
                _meta_synthesis_prompt(policy, kind, reports),
                system="You are the meta-chairman over three benches. Respond only with valid JSON.",
                temperature=0.2,
                model=chair_model,
            )
        return parse_llm_json(raw)
    except Exception:
        return None


def run_plenary(
    policy: str,
    kind: str = "policy",
    mode: str = "RIGOROUS",
    scenario_context: str = "",
    rosters: list[str] | None = None,
    chair_model: str | None = None,
    parallel: bool = True,
    on_progress=None,
    on_judge_complete=None,
    ctx=None,
) -> dict:
    """Run every roster independently (in parallel by default), then a meta-chairman
    reconciles them. COSTS TOKENS — roughly (rosters × one council) + 1 meta call.
    Progress/judgment callbacks are tagged with ``roster_id`` so the UI can group
    the live feed by bench.
    """
    import os
    from ..agents.judge import roster_ids as _roster_ids
    from ..llm import cost_tracker
    from ..vertical.context import get_vertical

    ctx = ctx or get_vertical()
    mode = normalise_mode(mode)
    chair_model = chair_model or os.getenv("CASCADE_COUNCIL_CHAIR_MODEL") or None
    roster_list = rosters or _roster_ids(ctx.judges_path)

    def _run_one(rid: str) -> dict:
        def _prog(p: dict) -> None:
            if on_progress:
                on_progress({**p, "roster_id": rid})

        def _jc(j: dict) -> None:
            if on_judge_complete:
                on_judge_complete({**j, "roster_id": rid})

        return run_council(policy, kind=kind, roster_id=rid, mode=mode,
                           scenario_context=scenario_context, chair_model=chair_model,
                           on_progress=_prog, on_judge_complete=_jc, ctx=ctx)

    results: dict[str, dict] = {}
    if parallel and len(roster_list) > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=len(roster_list)) as ex:
            futs = {ex.submit(_run_one, rid): rid for rid in roster_list}
            for fut in as_completed(futs):
                results[futs[fut]] = fut.result()
    else:
        for rid in roster_list:
            results[rid] = _run_one(rid)
    reports = [results[rid] for rid in roster_list]  # preserve roster order

    if on_progress:
        on_progress({"stage": "meta", "label": "Meta-chairman reconciling the three benches…"})
    with cost_tracker.track_usage() as meta_log:
        meta = _meta_synthesis(policy, kind, reports, chair_model)

    report = aggregate_plenary(policy, reports, meta, mode=mode, kind=kind)
    report["council_id"] = f"COUNCIL-{uuid.uuid4().hex[:8].upper()}"
    report["scenario_context"] = scenario_context
    summaries = [r.get("llm_usage", {}).get("summary", {}) for r in reports]
    summaries.append(cost_tracker.summarise(meta_log))
    report["llm_usage"] = {"summary": _merge_summaries(summaries)}
    return report
