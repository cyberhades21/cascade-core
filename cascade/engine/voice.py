"""
Voice layer — grounded humanization of simulation and council reports.

Turns the engine's raw output (percentages, severity indices, enum verdicts,
dispersion figures) into a top-of-report *human* read: a plain-speech bottom
line, number-with-plain-read metrics, a hedge driven by REAL uncertainty
signals, and — only when the data supports it — one grounded aside and one
contrarian read.

HARD RULE: this layer *rephrases and selects* from facts the engine already
computed. It never invents a name, number, or event. Two controls enforce that,
in priority order:

  1. (primary)  a strict system prompt that forbids any claim not entailed by the
                FACTS block and requires ``aside`` / ``contrarian_read`` to be the
                EMPTY STRING when nothing grounded exists — empty always beats a
                generic sentence.
  2. (backstop) an entity allow-set: any returned sentence asserting a proper
                noun that appears nowhere in the report's grounded source text is
                dropped. Catches the entity-fabrication class only.

Trust split of the ``voice`` block:
  * ``confidence_note`` and ``human_metrics`` are DETERMINISTIC (no LLM, zero
    fabrication surface, always present).
  * ``bottom_line`` is LLM with a deterministic fallback (always present).
  * ``aside`` / ``contrarian_read`` are the only purely-LLM fields and MAY BE
    EMPTY — there is no generic fallback for them.

Disable the LLM call entirely with ``CASCADE_VOICE_LAYER=0``; the deterministic
fields still render.
"""

from __future__ import annotations

import os
import re


# ── Deterministic phrase-maps (no LLM) ────────────────────────────────────────


def pct_to_plain(pct: float) -> str:
    """A percentage of the network → how an analyst would say it out loud."""
    p = float(pct or 0)
    if p < 5:
        return "almost none"
    if p < 15:
        return "a small minority"
    if p < 28:
        return "about a quarter"
    if p < 40:
        return "roughly a third"
    if p < 48:
        return "just under half"
    if p <= 52:
        return "about half"
    if p <= 62:
        return "a slim majority"
    if p <= 75:
        return "a clear majority"
    if p <= 90:
        return "the large majority"
    return "almost the entire network"


def severity_to_plain(index: float) -> str:
    """A 0–10 severity index → plain risk language."""
    i = float(index or 0)
    if i >= 8:
        return "very high risk"
    if i >= 6:
        return "high risk"
    if i >= 4:
        return "elevated risk"
    if i >= 2:
        return "manageable"
    return "low risk"


def soundness_to_plain(score: float) -> str:
    """A 0–100 council soundness score → plain footing language."""
    s = float(score or 0)
    if s >= 75:
        return "stands on solid ground"
    if s >= 60:
        return "broadly sound but needs work"
    if s >= 45:
        return "shaky — real flaws to fix"
    if s >= 30:
        return "on weak foundations"
    return "fundamentally broken"


def dispersion_to_plain(dispersion: float, confidence: str = "") -> str:
    """Score dispersion / confidence band → how aligned the panel was."""
    band = (confidence or "").upper()
    d = float(dispersion or 0)
    if band == "HIGH" or d <= 10:
        return "the panel was tightly aligned"
    if band == "MEDIUM" or d <= 20:
        return "the panel was somewhat split"
    return "the panel was genuinely divided"


# ── Entity allow-set + anti-fabrication guard (backstop) ──────────────────────

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z][A-Za-z.&'-]*")
_ABBR_TAIL = re.compile(r"(?:[A-Z]\.){1,3}$")


def _split_sentences(text: str) -> list[str]:
    """Split on '.'/'!'/'?' + whitespace, but don't break after a run of
    single-capital initials (e.g. "S.", "M.R.") — those are abbreviations,
    not sentence ends. Naive splitting here silently drops content: a
    dropped fragment mid-sentence truncates the whole rejoined string."""
    raw = _SENT_SPLIT.split(text)
    merged: list[str] = []
    for part in raw:
        if merged and _ABBR_TAIL.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged

# Capitalised tokens that are never a fabricated entity (connectors, pronouns,
# and generic institutional vocabulary that legitimately appears mid-text).
# Domain-specific safe words come from the vertical manifest's voice_safe_vocab.
_BASE_SAFE = {
    "the", "a", "an", "this", "that", "these", "those", "it", "its", "he", "she",
    "they", "we", "you", "i", "his", "her", "their", "our", "but", "and", "or",
    "if", "when", "while", "so", "yet", "treat", "read", "bottom", "line", "watch",
    "worth", "noting", "unrelated", "nothing", "expect", "give", "manage",
    "state", "government", "opposition", "north", "south", "east", "west",
    "party", "alliance", "bench", "benches", "panel", "council", "chairman",
    "chair", "policy", "proposal", "approve", "revise", "kill",
}


def _entity_words(allow_set: set[str], safe_vocab: tuple | list = ()) -> set[str]:
    words = set(_BASE_SAFE)
    for w in safe_vocab:
        words.add(str(w).lower().strip(".&'-"))
    for ent in allow_set:
        for w in _WORD.findall(str(ent)):
            words.add(w.lower().strip(".&'-"))
    return words


def _is_namelike(tok: str, idx: int) -> bool:
    # All-caps acronym anywhere (TVK, AIADMK, CCI) — the common fabrication shape.
    if len(tok) >= 2 and tok.isupper():
        return True
    # Capitalised word mid-sentence (a name), not a sentence-initial capital.
    return idx > 0 and tok[0].isupper() and any(c.islower() for c in tok[1:])


def strip_ungrounded(text: str, allow_set: set[str], safe_vocab: tuple | list = ()) -> str:
    """Drop any sentence asserting a proper noun absent from the report's grounded
    source. Backstop only — the system prompt is the primary control.
    ``safe_vocab`` extends the base allow-list with the vertical's domain terms."""
    if not text:
        return ""
    allowed = _entity_words(allow_set, safe_vocab)
    kept: list[str] = []
    for sent in _split_sentences(str(text).strip()):
        toks = _WORD.findall(sent)
        ok = True
        for i, t in enumerate(toks):
            if _is_namelike(t, i) and t.lower().strip(".&'-") not in allowed:
                ok = False
                break
        if ok and sent.strip():
            kept.append(sent.strip())
    return " ".join(kept).strip()


# ── Grounded LLM synthesis (one call; deterministic fallback) ─────────────────

_VOICE_SYS = (
    "You are the senior analyst writing the human top-of-report read — blunt, "
    "specific, consultant shorthand, the way a managing director briefs a partner "
    "over coffee. Respond only with valid JSON."
)


def _voice_enabled() -> bool:
    return os.getenv("CASCADE_VOICE_LAYER", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


def _synthesize(
    facts: dict, fallback_bottom_line: str, allow_set: set[str],
    fault_line_titles: list[str] | None = None,
    safe_vocab: tuple | list = (),
) -> dict:
    """One grounded LLM call → {bottom_line, aside, contrarian_read, at_a_glance,
    fault_line_headlines}.

    Degrades to the deterministic ``fallback_bottom_line`` (empty aside/contrarian,
    empty at_a_glance/fault_line_headlines) on any LLM/parse failure or when the
    layer is disabled. Every returned string is passed through the entity guard
    before it is trusted — the guard is sentence-granular, so at_a_glance bullets
    and fault-line headlines must be complete sentences (terminal punctuation) or
    they risk being evaluated as one fragment and dropped whole.

    ``fault_line_titles`` (when given) asks for a "finding as a sentence" per
    title — folded into this same call rather than issued as N separate calls.
    """
    base = {
        "bottom_line": fallback_bottom_line, "aside": "", "contrarian_read": "",
        "at_a_glance": [], "fault_line_headlines": {},
    }
    if not _voice_enabled():
        return base

    try:
        import json

        from ..llm.provider import get_llm_response
        from ..llm.json_parser import parse_llm_json
        from ..llm import cost_tracker

        fl_titles = [t for t in (fault_line_titles or []) if t][:5]
        fl_block = (
            (
                "\n\nFor EACH of these fault-line titles, also write a one-sentence "
                "finding-as-headline (state what the fault line IS, as a complete "
                "sentence, not a restatement of the short label): "
                + ", ".join(f'"{t}"' for t in fl_titles)
            )
            if fl_titles else ""
        )

        prompt = (
            "Write the human read for this completed analysis. Use ONLY the facts "
            "below. Do NOT introduce any name, number, party, place, event, or claim "
            "that is not present in FACTS. If the facts do not support a genuinely "
            "non-obvious aside or a real contrarian read, return an EMPTY STRING for "
            "that field — an empty field is correct and far better than a generic "
            "sentence.\n\nFACTS:\n"
            f"{json.dumps(facts, ensure_ascii=False, indent=2)}\n"
            f"{fl_block}\n\n"
            "Respond ONLY with a JSON object with EXACTLY these keys:\n"
            '  "bottom_line": one or two sentences a decision-maker reads first — '
            "plain speech, name the real verdict and the single most important "
            "consequence. No decimals-as-confidence, no jargon.\n"
            '  "aside": one sentence — a non-obvious observation the facts support '
            "(an anomaly, a cross-pressured actor, a public-vs-private gap). Must "
            'reference a real actor/fault line from FACTS. "" if nothing non-obvious.\n'
            '  "contrarian_read": one sentence — the minority or upside-surprise read '
            "grounded in the facts (a suppressed actor who could flip, a risk the "
            'consensus under-prices). "" if the facts do not support one.\n'
            '  "at_a_glance": an array of exactly 3 complete-sentence bullets (each '
            "ending in a period), the single most important facts a reader needs "
            "before anything else — the verdict and its consequence, the top fault "
            "line or finding, and the most volatile/exposed actor or bloc. Each "
            "bullet must be a standalone complete sentence grounded in FACTS.\n"
            '  "fault_line_headlines": a JSON object mapping each fault-line title '
            "above to a one-sentence finding-as-headline (complete sentence, ending "
            "in a period) — omit any title you cannot ground in FACTS. {} if none "
            "were given.\n"
            "No text outside the JSON object."
        )
        with cost_tracker.annotate(phase="voice", agent_id="voice"):
            raw = get_llm_response(prompt, system=_VOICE_SYS, temperature=0.3)
        data = parse_llm_json(raw)
    except Exception:
        return base

    bottom = strip_ungrounded(str(data.get("bottom_line", "")).strip(), allow_set, safe_vocab)
    aside = strip_ungrounded(str(data.get("aside", "")).strip(), allow_set, safe_vocab)
    contrarian = strip_ungrounded(str(data.get("contrarian_read", "")).strip(), allow_set, safe_vocab)

    glance_raw = data.get("at_a_glance", [])
    at_a_glance = [
        cleaned for b in (glance_raw if isinstance(glance_raw, list) else [])
        if (cleaned := strip_ungrounded(str(b).strip(), allow_set, safe_vocab))
    ][:3]

    headlines_raw = data.get("fault_line_headlines", {})
    fault_line_headlines = {
        str(title): cleaned
        for title, sentence in (headlines_raw.items() if isinstance(headlines_raw, dict) else [])
        if (cleaned := strip_ungrounded(str(sentence).strip(), allow_set, safe_vocab))
    }

    return {
        "bottom_line": bottom or fallback_bottom_line,
        "aside": aside,
        "contrarian_read": contrarian,
        "at_a_glance": at_a_glance,
        "fault_line_headlines": fault_line_headlines,
    }


# ── Simulation report → voice ─────────────────────────────────────────────────

_VERDICT_VERB = {
    "BACKFIRES": "this move backfires",
    "SPLITS THE NETWORK": "this splits the network",
    "HOLDS": "this holds",
    "CONTESTED": "this lands contested",
}


def _sim_allow_set(report: dict) -> set[str]:
    """Every grounded string a sim voice line is allowed to name."""
    allow: set[str] = set()
    stim = report.get("stimulus") or {}
    allow.add(str(stim.get("text", "")))
    allow.add(str(stim.get("issuing_entity", "")))
    for r in report.get("raw_reactions") or []:
        allow.add(str(r.get("agent_name", "")))
        allow.add(str(r.get("party", "")))
        allow.add(str(r.get("faction", "")))
    for fl in report.get("fault_lines") or []:
        allow.add(str(fl.get("title", "")))
        allow.add(str(fl.get("description", "")))
        allow.add(str(fl.get("triggered_by_agent", "")))
    for d in report.get("segment_heatmap") or []:
        allow.add(str(d.get("name", "")))
    for e in (report.get("narrative") or {}).get("entity_summaries") or []:
        allow.add(str(e.get("name", "")))
    return {a for a in allow if a}


def _sim_human_metrics(report: dict) -> list[dict]:
    agg = report.get("aggregate_sentiment") or {}
    supp = int(agg.get("supportive_percent", 0))
    opp = int(agg.get("tense_percent", 0)) + int(agg.get("hostile_percent", 0))
    metrics = [
        {"label": "Supportive", "value": f"{supp}%", "plain": f"{pct_to_plain(supp)} back it"},
        {"label": "Opposed", "value": f"{opp}%", "plain": f"{pct_to_plain(opp)} turn against it"},
    ]
    faults = report.get("fault_lines") or []
    if faults:
        top = faults[0]
        idx = top.get("severity_index", 0)
        metrics.append({
            "label": str(top.get("title", "Top fault line")).title(),
            "value": f"{idx}/10",
            "plain": severity_to_plain(idx),
        })
    return metrics


def _sim_confidence_note(report: dict) -> str:
    """Deterministic hedge from REAL uncertainty signals. Always present."""
    parts: list[str] = []

    diag = report.get("_internal_diagnostics") or {}
    dropped = int(diag.get("parse_failures_suppressed", 0) or 0)
    if dropped:
        parts.append(
            f"{dropped} agent reaction{'s' if dropped != 1 else ''} failed to parse and "
            "were dropped — the split is computed on the rest"
        )

    # A fault line cited by exactly one actor rests on a single voice.
    counts: dict[str, int] = {}
    for r in report.get("raw_reactions") or []:
        fl = r.get("fault_line")
        if fl:
            title = str(fl).upper().replace("_", " ")
            counts[title] = counts.get(title, 0) + 1
    for fl in report.get("fault_lines") or []:
        if counts.get(str(fl.get("title", "")), 0) == 1:
            parts.append(
                f"the {str(fl.get('title','')).title()} fault line rests on a single actor — "
                "treat it as directional, not settled"
            )
            break

    div = (report.get("narrative_intelligence") or {}).get("divergence_summary") or {}
    div_total = int(div.get("total", 0) or 0)
    if div_total:
        parts.append(
            f"{div_total} actor{'s' if div_total != 1 else ''} said one thing publicly and "
            "signalled another privately — the public sentiment read understates the real tension"
        )

    if not parts:
        return ("Reaction parse-rate was clean and no fault line rests on a lone actor — "
                "the read is well-supported.")
    note = "; ".join(parts)
    return "Read with care — " + note[0].lower() + note[1:] + "."


def _sim_facts(report: dict) -> dict:
    outcome = report.get("outcome") or {}
    agg = report.get("aggregate_sentiment") or {}
    stim = report.get("stimulus") or {}
    faults = report.get("fault_lines") or []
    div = (report.get("narrative_intelligence") or {}).get("divergence") or []
    actions = (report.get("narrative") or {}).get("action_items") or []
    return {
        "stimulus": str(stim.get("text", ""))[:300],
        "issued_by": str(stim.get("issuing_entity", "")),
        "verdict": outcome.get("verdict", ""),
        "supportive_percent": agg.get("supportive_percent", 0),
        "opposed_percent": int(agg.get("tense_percent", 0)) + int(agg.get("hostile_percent", 0)),
        "most_volatile_bloc": outcome.get("most_volatile_bloc", ""),
        "top_fault_lines": [
            {"title": fl.get("title", ""), "severity": fl.get("severity", ""),
             "severity_index": fl.get("severity_index", 0),
             "triggered_by": fl.get("triggered_by_agent", "")}
            for fl in faults[:3]
        ],
        "public_private_divergence": [
            {"actor": d.get("agent_name", ""), "party": d.get("party", ""),
             "publicly": str(d.get("public_statement", ""))[:160],
             "privately": str(d.get("internal_conflict", ""))[:160],
             "risk": d.get("risk_label", "")}
            for d in div[:2]
        ],
        "top_action": (
            {"target": actions[0].get("target", ""), "move": actions[0].get("action", "")}
            if actions else {}
        ),
    }


def _sim_fallback_bottom_line(report: dict) -> str:
    outcome = report.get("outcome") or {}
    agg = report.get("aggregate_sentiment") or {}
    verb = _VERDICT_VERB.get(str(outcome.get("verdict", "")).upper(), "this lands contested")
    opp = int(agg.get("tense_percent", 0)) + int(agg.get("hostile_percent", 0))
    crit = sum(1 for fl in (report.get("fault_lines") or []) if fl.get("severity") == "CRITICAL")
    tail = (f", and {crit} fault line{'s are' if crit != 1 else ' is'} critical."
            if crit else ".")
    opp_phrase = pct_to_plain(opp)
    return f"Bottom line — {verb}. {opp_phrase[0].upper()}{opp_phrase[1:]} of the network turns against it{tail}"


def build_voice_sim(report: dict, ctx=None) -> dict:
    """Attachable ``voice`` block for a simulation report. Never raises.
    ``ctx`` (VerticalContext) supplies the domain safe-vocab for the entity guard."""
    try:
        safe = tuple(ctx.manifest.voice_safe_vocab) if ctx is not None else ()
        allow = _sim_allow_set(report)
        fl_titles = [str(fl.get("title", "")) for fl in (report.get("fault_lines") or [])[:5] if fl.get("title")]
        synth = _synthesize(_sim_facts(report), _sim_fallback_bottom_line(report), allow, fl_titles, safe_vocab=safe)
        return {
            "bottom_line": synth["bottom_line"],
            "confidence_note": _sim_confidence_note(report),
            "human_metrics": _sim_human_metrics(report),
            "aside": synth["aside"],
            "contrarian_read": synth["contrarian_read"],
            "at_a_glance": synth["at_a_glance"],
            "fault_line_headlines": synth["fault_line_headlines"],
        }
    except Exception:
        return {
            "bottom_line": _sim_fallback_bottom_line(report),
            "confidence_note": "", "human_metrics": [], "aside": "", "contrarian_read": "",
            "at_a_glance": [], "fault_line_headlines": {},
        }


# ── Council report → voice ────────────────────────────────────────────────────


def _council_allow_set(report: dict) -> set[str]:
    allow: set[str] = {str(report.get("policy", "")), str(report.get("roster_label", ""))}
    for j in report.get("judgments") or []:
        allow.add(str(j.get("judge_name", "")))
        allow.add(str(j.get("axis", "")))
    for r in report.get("redline") or report.get("unified_redline") or []:
        allow.add(str(r.get("raised_by", "")))
        allow.add(str(r.get("raised_by_bench", "")))
        allow.add(str(r.get("fix", "")))
    for b in report.get("roster_breakdown") or []:
        allow.add(str(b.get("roster_label", "")))
    allow.add(str(report.get("strongest_dissent", "")))
    allow.add(str(report.get("disagreement", "")))
    return {a for a in allow if a}


def _council_human_metrics(report: dict) -> list[dict]:
    score = report.get("soundness_score", report.get("combined_soundness", 0))
    tally = report.get("verdict_tally") or {}
    disp = report.get("score_dispersion", 0)
    metrics = [
        {"label": "Soundness", "value": f"{score}/100", "plain": soundness_to_plain(score)},
    ]
    if tally:
        a, r, k = tally.get("APPROVE", 0), tally.get("REVISE", 0), tally.get("KILL", 0)
        unit = "benches" if report.get("plenary") else "judges"
        metrics.append({
            "label": "Panel", "value": f"{a}-{r}-{k}",
            "plain": f"{a} of the {unit} would approve, {r} revise, {k} kill",
        })
    metrics.append({
        "label": "Spread", "value": f"±{disp}",
        "plain": dispersion_to_plain(disp, report.get("confidence", "")),
    })
    return metrics


def _council_confidence_note(report: dict) -> str:
    """Deterministic hedge. ``chairman_disagrees_with_panel`` and a divided bench
    get explicit, guaranteed phrasing — a human analyst always flags these."""
    parts: list[str] = []

    if report.get("chairman_disagrees_with_panel"):
        parts.append("the chair overrode the panel's modal verdict here — treat the headline "
                     "call as contested, not settled")

    agreement = (report.get("agreement_label") or "").upper()
    if agreement == "DIVIDED":
        parts.append("all three benches landed on different verdicts — this is a genuinely "
                     "unsettled call")
    elif agreement == "SPLIT":
        parts.append("the benches split — read the disagreement, not just the headline")

    parts.append(dispersion_to_plain(report.get("score_dispersion", 0), report.get("confidence", "")))

    note = "; ".join(p for p in parts if p)
    return "Read with care — " + note[0].lower() + note[1:] + "."


def _council_facts(report: dict) -> dict:
    redline = report.get("redline") or report.get("unified_redline") or []
    return {
        "proposal": str(report.get("policy", ""))[:300],
        "verdict": report.get("consensus_verdict", report.get("meta_verdict", "")),
        "soundness": report.get("soundness_score", report.get("combined_soundness", 0)),
        "confidence": report.get("confidence", ""),
        "verdict_tally": report.get("verdict_tally", {}),
        "chair_overrode_panel": bool(report.get("chairman_disagrees_with_panel")),
        "agreement": report.get("agreement_label", ""),
        "strongest_dissent": str(report.get("strongest_dissent", ""))[:200],
        "disagreement": str(report.get("disagreement", ""))[:200],
        "top_fixes": [
            {"fix": str(r.get("fix", ""))[:160], "raised_by": r.get("raised_by", r.get("raised_by_bench", ""))}
            for r in redline[:3]
        ],
    }


def _council_fallback_bottom_line(report: dict) -> str:
    headline = str(report.get("headline", "")).strip()
    if headline:
        return headline
    verdict = report.get("consensus_verdict", report.get("meta_verdict", "REVISE"))
    score = report.get("soundness_score", report.get("combined_soundness", 0))
    return f"Bottom line — the panel returns {verdict} at {round(float(score or 0))}/100; {soundness_to_plain(score)}."


def build_voice_council(report: dict, ctx=None) -> dict:
    """Attachable ``voice`` block for a council / plenary report. Never raises.
    ``ctx`` (VerticalContext) supplies the domain safe-vocab for the entity guard."""
    try:
        safe = tuple(ctx.manifest.voice_safe_vocab) if ctx is not None else ()
        allow = _council_allow_set(report)
        synth = _synthesize(_council_facts(report), _council_fallback_bottom_line(report), allow, safe_vocab=safe)
        return {
            "bottom_line": synth["bottom_line"],
            "confidence_note": _council_confidence_note(report),
            "human_metrics": _council_human_metrics(report),
            "aside": synth["aside"],
            "contrarian_read": synth["contrarian_read"],
            "at_a_glance": synth["at_a_glance"],
        }
    except Exception:
        return {
            "bottom_line": _council_fallback_bottom_line(report),
            "confidence_note": "", "human_metrics": [], "aside": "", "contrarian_read": "",
            "at_a_glance": [],
        }
