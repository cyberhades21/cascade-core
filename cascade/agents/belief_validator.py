"""Belief alignment validation for agent reactions.

After an LLM produces a reaction for a named real-world actor, this validator
runs a SECOND LLM call asking whether the reaction is consistent with the
actor's documented public positions. If misaligned, the engine regenerates the
reaction once with a corrective hint injected into the prompt.

Scope: applied only to agent types the vertical flags with
``belief_validate: true`` — the named entities whose documented record is
worth enforcing. Activation additionally requires CASCADE_BELIEF_VALIDATE=1.
"""

from __future__ import annotations

from typing import Tuple

from ..llm.json_parser import parse_llm_json
from ..llm.provider import get_llm_response
from .base import Agent


def _system_prompt(agent: Agent) -> str:
    domain = ""
    ctx = agent.vertical
    if ctx is not None:
        domain = ctx.manifest.description or ctx.manifest.name
    lead = (
        f"You are a fact-checking analyst for this domain: {domain}. "
        if domain else "You are a fact-checking analyst. "
    )
    return (
        lead
        + "Your only job is to judge whether a simulated reaction matches what the "
        "real-world actor would plausibly do, given their documented public record. "
        "Respond strictly with valid JSON. Be biased toward MATCHES — only flag clear, "
        "documented contradictions."
    )


def _pick_relevant_quotes(corpus_for_agent: dict, stimulus: dict, max_quotes: int = 3) -> list[dict]:
    """Pick the most topically-relevant quotes for a given stimulus from the agent's corpus."""
    stim_text = (stimulus.get("text") or "").lower()
    matched_topic = None
    for topic in corpus_for_agent.keys():
        if topic.replace("_", " ") in stim_text or any(
            w in stim_text for w in topic.split("_") if len(w) > 4
        ):
            matched_topic = topic
            break
    if not matched_topic:
        matched_topic = next(iter(corpus_for_agent.keys()), None)
    if not matched_topic:
        return []
    return corpus_for_agent[matched_topic][:max_quotes]


def validate_belief_alignment(
    agent: Agent,
    stimulus: dict,
    reaction: dict,
    web_context: str,
) -> Tuple[bool, str, str | None]:
    """Check whether the agent's reaction aligns with their documented record.

    Returns: (aligned, explanation, regenerate_hint)
      - aligned: True if the reaction is consistent (or close enough — minor
                 tonal differences are aligned).
      - explanation: <=2 sentences explaining the judgement.
      - regenerate_hint: None if aligned; otherwise a single corrective sentence
                        the engine injects into the regeneration prompt.

    On any LLM/parse failure, defaults to aligned=True (fail-open) so a flaky
    validator never blocks the simulation.
    """
    historical = (agent.historical_profile or "")[:600]
    traits = ", ".join(agent.behavioral_traits or [])
    sensitivity = ", ".join(agent.sensitivity_tags or [])
    web_snippet = (web_context or "").strip()[:1500] or "(no live web context available)"

    # Voice corpus: inject verbatim quotes if available for this agent
    voice_block = ""
    voice_corpus = stimulus.get("_voice_corpus", {})
    agent_corpus = voice_corpus.get(agent.id, {})
    if agent_corpus:
        relevant = _pick_relevant_quotes(agent_corpus, stimulus)
        if relevant:
            quote_lines = "\n".join(
                f'  - [{q.get("date", "")} — {q.get("context", "")}]: "{q["quote"]}"'
                for q in relevant
            )
            voice_block = f"\nACTOR'S DOCUMENTED VERBATIM POSITIONS:\n{quote_lines}\n"

    # Relationship context: surface key allies/rivals as constraints
    rels_block = ""
    rels = (agent.attributes or {}).get("relationships", {})
    if rels:
        rivals = [(k, v) for k, v in rels.items() if v <= -0.4]
        allies = [(k, v) for k, v in rels.items() if v >= 0.4]
        parts = []
        if allies:
            parts.append("Allies: " + ", ".join(f"{k} ({v:+.2f})" for k, v in sorted(allies, key=lambda x: -x[1])))
        if rivals:
            parts.append("Rivals: " + ", ".join(f"{k} ({v:+.2f})" for k, v in sorted(rivals, key=lambda x: x[1])))
        if parts:
            rels_block = "\nDOCUMENTED RELATIONSHIPS (treat as constraints): " + "; ".join(parts) + "\n"

    prompt = f"""ACTOR: {agent.name} ({agent.type}, Tier {agent.tier})

DOCUMENTED HISTORICAL PROFILE:
{historical}

BEHAVIORAL TRAITS: {traits or '(none recorded)'}
SENSITIVITY ISSUES: {sensitivity or '(none recorded)'}
{voice_block}{rels_block}
LIVE WEB CONTEXT (recent real-world facts about this actor or the issue):
{web_snippet}

STIMULUS THE ACTOR REACTED TO:
  Issued by: {stimulus.get('issuing_entity', 'unknown')}
  Statement: {stimulus.get('text', '')[:600]}

THE ACTOR'S REACTION:
  Action chosen: {reaction.get('action', 'silent')}
  Reason given: {str(reaction.get('reason', ''))[:400]}
  Public statement: {str(reaction.get('public_statement', ''))[:300]}

TASK: Would the real {agent.name} plausibly take this action in response to this stimulus,
given their documented public record? Set "plausible" = true if YES, false if NO.

CRITICAL DISTINCTIONS — read carefully:
- If ACTOR'S DOCUMENTED VERBATIM POSITIONS are provided above, check whether the
  public_statement materially contradicts any quoted position without a documented
  intervening shift. If so, mark plausible=false.
- "Action: oppose" against a STIMULUS does NOT mean the actor is contradicting their own
  historical positions. It means they are opposing the policy IN the stimulus.
  Example: an actor whose founding identity is opposing policy X choosing "oppose" against
  a new instance of policy X is HIGHLY plausible. plausible=true.

- Only flag plausible=false when the action would REVERSE the actor's documented identity.
  Example: an actor built on decades of opposing X choosing "support" for X → plausible=false.
  Example: a subsidiary unit publicly attacking its own parent organization's flagship
  policy → plausible=false (subsidiaries do not publicly attack the parent's core moves).

- For NEW issues not in the historical profile, default to plausible=true unless the
  action openly contradicts the actor's known ideology or alliance commitments.

- Minor tonal differences, stylistic variations, or "the reaction is too strong/too soft" are
  NOT misalignment. plausible=true.

Respond with ONLY a JSON object — no prose, no markdown:
{{
  "plausible": true | false,
  "explanation": "<=2 sentences explaining the judgement, citing specific historical evidence",
  "regenerate_hint": null if plausible, else "<one sentence pointing out the contradiction>"
}}"""

    try:
        raw = get_llm_response(prompt, system=_system_prompt(agent))
        parsed = parse_llm_json(raw)
        # Accept either "plausible" (new) or "aligned" (legacy). Default True
        # (fail-open) on missing key.
        if "plausible" in parsed:
            aligned = bool(parsed.get("plausible", True))
        else:
            aligned = bool(parsed.get("aligned", True))
        explanation = str(parsed.get("explanation", "")).strip()[:400] or "no explanation provided"
        hint_raw = parsed.get("regenerate_hint")
        hint = None if (aligned or hint_raw in (None, "", "null")) else str(hint_raw).strip()[:300]
        return aligned, explanation, hint
    except Exception as exc:
        # Fail-open: a broken validator should never block a simulation.
        return True, f"validator_error: {str(exc)[:100]}", None
