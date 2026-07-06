"""
Council fact-check layer — post-panel verification of the judges' factual claims.

The Council judges a proposal *purely on reasoning*; it deliberately gives the
judges no web access, because feeding them a shared briefing would collapse the
panel independence the method depends on. This layer is the opposite move: it
runs AFTER the verdict is in. It pulls the load-bearing factual claims the judges
made — the assertions in their ``fatal_flaws`` / ``key_risk`` and the chairman's
``strongest_dissent`` that name a real law, number, precedent, or institution,
which is exactly where an LLM fabricates confident-sounding specifics — checks a
small sample against the web, and labels each SUPPORTED / CONTESTED /
UNVERIFIABLE *with its sources*.

The point is to make the verdict CHECKABLE (verify-me, not trust-me), not to make
it *sound* more authoritative. A DuckDuckGo/Wikipedia/Tavily snippet check is a
weak-to-moderate signal: it catches egregious fabrication and surfaces sources,
and it returns UNVERIFIABLE often and honestly. The default status is
UNVERIFIABLE — we never imply a confirmation we do not have, and a claim with no
sources can never be SUPPORTED.

Budget (fixed, independent of panel size, even for a plenary): **2 LLM calls +
≤6 web searches**. Stage 1 (1 call) decomposes the panel into ≤6 atomic checkable
claims; stage 2 runs one ``web_search`` per claim (in a thread pool); stage 3
(1 call) adjudicates them all against their snippets in a single batched call.

Structure mirrors ``voice.py``: pure, unit-testable helpers + impure stages that
each degrade gracefully, behind a never-raises ``build_fact_check_council``.
Disable the whole layer with ``CASCADE_COUNCIL_FACT_CHECK=0``; override the
model with ``CASCADE_COUNCIL_FACTCHECK_MODEL``.
"""

from __future__ import annotations

import json
import os
import re

_VALID_STATUS = ("SUPPORTED", "CONTESTED", "UNVERIFIABLE")
_MAX_CLAIMS = 6
_MAX_CANDIDATES = 20

_FACT_CHECK_SYS = (
    "You are a meticulous fact-checker. You separate checkable factual claims from "
    "opinions and predictions, and you never assert a confirmation the evidence "
    "does not support. Respond only with valid JSON."
)


def _fact_check_enabled() -> bool:
    return os.getenv("CASCADE_COUNCIL_FACT_CHECK", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _factcheck_model() -> str | None:
    return os.getenv("CASCADE_COUNCIL_FACTCHECK_MODEL", "").strip() or None


def _coerce_status(value, default: str = "UNVERIFIABLE") -> str:
    v = str(value or "").strip().upper()
    return v if v in _VALID_STATUS else default


def _parse_json_array(raw: str) -> list:
    """Pull the first JSON array out of an LLM completion (``parse_llm_json`` only
    handles objects). Returns [] on anything unparseable."""
    m = re.search(r"\[[\s\S]*\]", raw or "")
    if not m:
        return []
    data = json.loads(m.group(0))
    return data if isinstance(data, list) else []


# ── Pure: gather load-bearing candidate claims (no LLM/web) ───────────────────


def _candidate(text, raised_by, axis, verdict_critical) -> dict:
    return {
        "text": str(text or "").strip(),
        "raised_by": str(raised_by or "Panel"),
        "axis": str(axis or ""),
        "verdict_critical": bool(verdict_critical),
    }


def _judgment_candidates(judgments, bench: str = "") -> list[dict]:
    """Every judge's fatal_flaws (always verdict-critical) + key_risk (critical only
    when that judge voted KILL). ``strengths`` are intentionally excluded."""
    out: list[dict] = []
    for j in judgments or []:
        name = j.get("judge_name") or j.get("judge_id") or "A judge"
        if bench:
            name = f"{name} · {bench}"
        axis = j.get("axis", "")
        is_kill = str(j.get("verdict", "")).strip().upper() == "KILL"
        for f in (j.get("fatal_flaws") or []):
            out.append(_candidate(f, name, axis, True))
        kr = (j.get("key_risk") or "").strip()
        if kr:
            out.append(_candidate(kr, name, axis, is_kill))
    return out


def _gather_claim_candidates(report: dict) -> list[dict]:
    """Collect the load-bearing text the layer will mine for checkable claims:
    every judge's fatal_flaws + key_risk, plus the chairman/meta dissent and the
    top redline rationales. Pure; deduped by text, capped at ``_MAX_CANDIDATES``."""
    cands: list[dict] = []
    if report.get("plenary"):
        for r in report.get("reports") or []:
            cands += _judgment_candidates(r.get("judgments"), bench=r.get("roster_label", ""))
        diss = (report.get("disagreement") or "").strip()
        if diss:
            cands.append(_candidate(diss, "Meta-chairman", "reconciliation", True))
        for r in (report.get("unified_redline") or [])[:3]:
            rat = (r.get("rationale") or "").strip()
            if rat:
                cands.append(_candidate(rat, r.get("raised_by_bench", "Panel"), "redline", False))
    else:
        cands += _judgment_candidates(report.get("judgments"))
        diss = (report.get("strongest_dissent") or "").strip()
        if diss:
            cands.append(_candidate(diss, "Chairman", "synthesis", True))
        for r in (report.get("redline") or [])[:3]:
            rat = (r.get("rationale") or "").strip()
            if rat:
                cands.append(_candidate(rat, r.get("raised_by", "Panel"), "redline", False))

    seen: set[str] = set()
    out: list[dict] = []
    for c in cands:
        key = c["text"].lower()
        if c["text"] and key not in seen:
            seen.add(key)
            out.append(c)
    return out[:_MAX_CANDIDATES]


# ── Pure: roll the adjudicated claims into a summary (no LLM/web) ──────────────


def _summarize_claims(claims: list[dict]) -> dict:
    """Tally the per-claim statuses into a headline + a flag. The flag is non-empty
    iff a verdict-critical claim could not be corroborated — the case an analyst
    most needs surfaced."""
    checked = len(claims)
    supported = sum(1 for c in claims if c.get("status") == "SUPPORTED")
    contested = sum(1 for c in claims if c.get("status") == "CONTESTED")
    unverifiable = sum(1 for c in claims if c.get("status") == "UNVERIFIABLE")

    unsupported_critical = [
        c for c in claims if c.get("verdict_critical") and c.get("status") != "SUPPORTED"
    ]
    flag = ""
    if unsupported_critical:
        n = len(unsupported_critical)
        worst = unsupported_critical[0]
        flag = (
            f"{n} verdict-critical claim{'s' if n != 1 else ''} could not be corroborated — "
            f"e.g. \"{str(worst.get('claim',''))[:140]}\""
            + (f" ({worst.get('raised_by','')})" if worst.get("raised_by") else "")
            + "."
        )

    if not checked:
        headline = "No checkable factual claims were found in the panel's reasoning."
    else:
        tail = ""
        if contested:
            tail += f", {contested} contested"
        if unverifiable:
            tail += f", {unverifiable} unverifiable"
        headline = (
            f"{supported} of {checked} load-bearing claim{'s' if checked != 1 else ''} "
            f"corroborated{tail}."
        )

    return {
        "checked": checked,
        "supported": supported,
        "contested": contested,
        "unverifiable": unverifiable,
        "headline": headline,
        "flag": flag,
    }


# ── Impure stages (each degrades gracefully) ──────────────────────────────────


def _extract_claims(candidates: list[dict], model: str | None) -> list[dict]:
    """Stage 1: one LLM call → up to ``_MAX_CLAIMS`` atomic, checkable factual
    claims, each carrying the provenance of the candidate it came from. Returns []
    on any LLM/parse failure (→ the layer reports ``status: "skipped"``)."""
    from ..llm.provider import get_llm_response
    from ..llm import cost_tracker

    numbered = "\n".join(f"  [{i}] ({c['raised_by']}) {c['text']}" for i, c in enumerate(candidates))
    prompt = (
        "Below are statements an expert panel made while judging a proposal. Extract "
        "the CHECKABLE FACTUAL CLAIMS — assertions about the world that could be "
        "verified or falsified against public sources: specific laws or articles, "
        "named precedents or past events, statistics or figures, institutional facts. "
        "IGNORE pure value-judgments, predictions, and recommendations — they are not "
        "checkable.\n"
        f"\nSTATEMENTS:\n{numbered}\n\n"
        f"Return at most {_MAX_CLAIMS} claims, the most load-bearing first. Respond "
        "ONLY with a JSON array; each element EXACTLY:\n"
        '  {"claim": one self-contained factual sentence restating the assertion,\n'
        '   "query": a concise web-search query that would surface evidence for it,\n'
        '   "source_index": the integer index [n] of the statement it came from}\n'
        "If there are no checkable factual claims, return []. No text outside the JSON array."
    )
    try:
        with cost_tracker.annotate(phase="council_fact_check", agent_id="extract"):
            raw = get_llm_response(prompt, system=_FACT_CHECK_SYS, temperature=0.1, model=model)
        items = _parse_json_array(raw)
    except Exception:
        return []

    claims: list[dict] = []
    for it in items[:_MAX_CLAIMS]:
        if not isinstance(it, dict):
            continue
        claim = str(it.get("claim", "")).strip()
        if not claim:
            continue
        query = str(it.get("query", "")).strip() or claim
        try:
            si = int(it.get("source_index"))
        except (TypeError, ValueError):
            si = -1
        prov = candidates[si] if 0 <= si < len(candidates) else {}
        claims.append({
            "claim": claim,
            "query": query,
            "raised_by": prov.get("raised_by", "Panel"),
            "axis": prov.get("axis", ""),
            "verdict_critical": bool(prov.get("verdict_critical", False)),
        })
    return claims


def _search_claim(query: str) -> tuple[str, list[dict]]:
    """Stage 2: one web search for a claim → (snippets_text, sources). Sources keep
    the ``{source,url,date,title}`` shape used elsewhere. ("", []) on any failure."""
    from ..llm.tools import web_search

    try:
        results = web_search(query, max_results=3)
    except Exception:
        return "", []

    snippets: list[str] = []
    sources: list[dict] = []
    seen: set[str] = set()
    for r in results or []:
        snip = (r.get("snippet") or "").strip()
        if not snip or r.get("source") == "error":
            continue
        date_tag = f" [{r['date'][:10]}]" if r.get("date") else ""
        snippets.append(f"[{r.get('source', 'web')}{date_tag}] {snip[:280]}")
        url = r.get("url", "")
        if url and url not in seen:
            seen.add(url)
            sources.append({
                "source": r.get("source", ""),
                "url": url,
                "date": (r.get("date") or "")[:10],
                "title": (r.get("title") or "")[:160],
            })
    return "\n".join(snippets[:3]), sources[:3]


def _adjudicate(claims: list[dict], evidence: list[str], model: str | None) -> list[dict]:
    """Stage 3: one batched LLM call labelling each claim against its own snippets.
    Returns a list aligned by index with ``{status, finding}``. On any failure every
    claim degrades to UNVERIFIABLE."""
    from ..llm.provider import get_llm_response
    from ..llm import cost_tracker

    fallback = [{"status": "UNVERIFIABLE", "finding": ""} for _ in claims]

    blocks = []
    for i, c in enumerate(claims):
        ev = (evidence[i].strip() if i < len(evidence) else "") or "  (no web results)"
        blocks.append(f"[{i}] CLAIM: {c['claim']}\nEVIDENCE:\n{ev}")
    prompt = (
        "Judge each claim below ONLY against its own EVIDENCE snippets. Use exactly "
        "one status per claim:\n"
        "  SUPPORTED — a snippet substantively confirms the claim;\n"
        "  CONTESTED — a snippet contradicts it, or the evidence is mixed;\n"
        "  UNVERIFIABLE — no snippet actually addresses the claim (this is the DEFAULT "
        "when unsure or when there are no results). Never mark SUPPORTED without a "
        "snippet that backs it.\n\n"
        "CLAIMS:\n" + "\n\n".join(blocks) + "\n\n"
        "Respond ONLY with a JSON array aligned to the claim indices; each element "
        'EXACTLY: {"index": int, "status": "SUPPORTED"|"CONTESTED"|"UNVERIFIABLE", '
        '"finding": one sentence stating what the evidence shows (or what is missing), '
        "using only names and facts present in the claim or its evidence}. No text "
        "outside the JSON array."
    )
    try:
        with cost_tracker.annotate(phase="council_fact_check", agent_id="adjudicate"):
            raw = get_llm_response(prompt, system=_FACT_CHECK_SYS, temperature=0.1, model=model)
        items = _parse_json_array(raw)
    except Exception:
        return fallback

    out = list(fallback)
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            idx = int(it.get("index"))
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(out):
            out[idx] = {
                "status": _coerce_status(it.get("status")),
                "finding": str(it.get("finding", "")).strip(),
            }
    return out


# ── Entry point (never raises) ────────────────────────────────────────────────


def build_fact_check_council(report: dict) -> dict:
    """Attachable ``fact_check`` block for a council / plenary report. Never raises.

    Returns ``status: "skipped"`` when the layer is disabled or no checkable claim
    was found, ``"error"`` on an unexpected failure, and ``"complete"`` otherwise.
    """
    skipped = {"status": "skipped", "claims": [], "summary": _summarize_claims([])}
    if not _fact_check_enabled():
        return skipped

    try:
        from concurrent.futures import ThreadPoolExecutor

        from ..llm import cost_tracker
        from ..engine.voice import strip_ungrounded

        candidates = _gather_claim_candidates(report)
        if not candidates:
            return skipped

        model = _factcheck_model()
        with cost_tracker.track_usage() as usage_log:
            claims = _extract_claims(candidates, model)
            if not claims:
                return {**skipped, "llm_usage": {"summary": cost_tracker.summarise(usage_log)}}

            # Stage 2: one web search per claim, in parallel (bounded by _MAX_CLAIMS).
            with ThreadPoolExecutor(max_workers=min(len(claims), _MAX_CLAIMS)) as ex:
                searched = list(ex.map(lambda c: _search_claim(c["query"]), claims))
            evidence = [s[0] for s in searched]
            per_claim_sources = [s[1] for s in searched]

            verdicts = _adjudicate(claims, evidence, model)
            usage = cost_tracker.summarise(usage_log)

        out_claims: list[dict] = []
        for i, c in enumerate(claims):
            v = verdicts[i] if i < len(verdicts) else {"status": "UNVERIFIABLE", "finding": ""}
            srcs = per_claim_sources[i] if i < len(per_claim_sources) else []
            status = _coerce_status(v.get("status"))
            # Honesty backstop: a claim with no sources can never be SUPPORTED.
            if not srcs and status == "SUPPORTED":
                status = "UNVERIFIABLE"
            # Ground the finding: it may only name entities from the claim or its
            # own evidence (reuses the voice layer's anti-fabrication guard).
            allow = {c["claim"]}
            if i < len(evidence):
                allow.add(evidence[i])
            for s in srcs:
                allow.add(s.get("title", ""))
                allow.add(s.get("source", ""))
            finding = strip_ungrounded(str(v.get("finding", "")).strip(), allow)
            out_claims.append({
                "claim": c["claim"],
                "raised_by": c["raised_by"],
                "axis": c["axis"],
                "verdict_critical": c["verdict_critical"],
                "status": status,
                "finding": finding,
                "sources": srcs,
            })

        return {
            "status": "complete",
            "claims": out_claims,
            "summary": _summarize_claims(out_claims),
            "llm_usage": {"summary": usage},
        }
    except Exception:
        return {"status": "error", "claims": [], "summary": _summarize_claims([])}
