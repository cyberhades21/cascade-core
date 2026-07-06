"""Prompt-block builders for agent evaluation.

Each function computes the Python-side context (derived numbers, loyalty
splits, memory hints) and delegates the *language* to the vertical's templates
via ``agent.vertical.render_block`` — per-type template first, then the
vertical's shared template, then the built-in generic fallback.

This module replaces the per-type ``if self.type == "…"`` prompt methods that
previously hardcoded one domain's field names and framing into the agent class.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.memory import load_memory

if TYPE_CHECKING:
    from .base import Agent


# ── identity / profile ────────────────────────────────────────────────────────

def identity(agent: "Agent") -> str:
    ctx = agent.vertical
    return ctx.render_block(
        "identity",
        agent_type=agent.type,
        agent=agent,
        type_display=ctx.type_config(agent.type).display_name or agent.type,
    )


def affiliations(agent: "Agent") -> str:
    """Split loyalty_scores into allegiance vs base-composition lines using the
    manifest's declared key prefixes."""
    if not agent.loyalty_scores:
        return ""
    m = agent.vertical.manifest
    aff_prefixes = tuple(m.affiliation_prefixes)
    base_prefixes = tuple(m.base_prefixes)

    aff = {
        k: v for k, v in agent.loyalty_scores.items()
        if (aff_prefixes and k.startswith(aff_prefixes)) or k == agent.id
    }
    base = {
        k: v for k, v in agent.loyalty_scores.items()
        if base_prefixes and k.startswith(base_prefixes) and k != agent.id
    }

    def _label(key: str) -> str:
        disp = agent.vertical.issuers.display(key)
        return disp if disp else key

    lines = []
    if aff:
        ranked = sorted(aff.items(), key=lambda x: -x[1])
        lines.append(
            m.affiliation_label + ": "
            + ", ".join(f"{_label(k)} {v:.2f}" for k, v in ranked)
        )
    if base:
        ranked = sorted(base.items(), key=lambda x: -x[1])
        lines.append(
            m.base_label + ": "
            + ", ".join(f"{_label(k)} {v:.2f}" for k, v in ranked)
        )
    return ("  " + "\n  ".join(lines) + "\n") if lines else ""


def derived_sensitivities(agent: "Agent") -> list[str]:
    """Extra sensitivity tags: manifest attribute-threshold rules plus the
    engine-level rebel/status heuristics."""
    out: list[str] = []
    a = agent.attributes or {}
    for rule in agent.vertical.manifest.derived_sensitivity_rules:
        if rule.attr in a and rule.applies(a.get(rule.attr)):
            out.append(rule.tag)
    if agent.rebel_tendency >= 0.6:
        out.append("rebel-prone")
    if agent.rebel_tendency <= 0.1:
        out.append("loyalist-disposition")
    status = (a.get("status") or "").lower()
    if status:
        if "opposition" in status:
            out.append("in-opposition")
        if "ruling" in status or "incumbent" in status:
            out.append("in-government")
    return out


def disposition(agent: "Agent") -> str:
    """Sentiment baseline + rebel tendency with plain-language descriptors."""
    sent = agent.current_sentiment
    if sent <= -0.4:
        sent_desc = "hostile/aggrieved"
    elif sent <= -0.1:
        sent_desc = "negative-leaning"
    elif sent < 0.1:
        sent_desc = "neutral"
    elif sent < 0.4:
        sent_desc = "supportive-leaning"
    else:
        sent_desc = "strongly supportive"

    status = (agent.attributes or {}).get("status", "")
    incumbent = agent.vertical.incumbent_display()
    if status == "principal_opposition" and incumbent:
        sent_note = f" (baseline reflects your status as the principal opposition under {incumbent})"
    elif status in ("ruling", "incumbent"):
        sent_note = " (baseline reflects your incumbency)"
    else:
        sent_note = ""

    if agent.rebel_tendency <= 0.1:
        rebel_desc = "low — you almost never break from your side's line"
    elif agent.rebel_tendency <= 0.3:
        rebel_desc = "moderate — you usually toe the line but will dissent on principle"
    elif agent.rebel_tendency <= 0.6:
        rebel_desc = "elevated — you have a record of breaking ranks"
    else:
        rebel_desc = "high — you are a habitual rebel / line-crosser"

    return agent.vertical.render_block(
        "disposition",
        agent_type=agent.type,
        agent=agent,
        sentiment=sent,
        sentiment_desc=sent_desc,
        sentiment_note=sent_note,
        rebel_tendency=agent.rebel_tendency,
        rebel_desc=rebel_desc,
    )


def relationships(agent: "Agent") -> str:
    """Surface the relationships dict as ally/rival/neutral lines."""
    rels = (agent.attributes or {}).get("relationships", {})
    if not rels:
        return ""
    allies = [(k, v) for k, v in rels.items() if v >= 0.4]
    rivals = [(k, v) for k, v in rels.items() if v <= -0.4]
    neutral = [(k, v) for k, v in rels.items() if -0.4 < v < 0.4 and abs(v) > 0.1]
    lines = []
    if allies:
        lines.append(
            "  Your allies (coordinate with, expect support from): "
            + ", ".join(f"{k} ({v:+.2f})" for k, v in sorted(allies, key=lambda x: -x[1]))
        )
    if rivals:
        lines.append(
            "  Your rivals (attack, contrast against, treat as zero-sum): "
            + ", ".join(f"{k} ({v:+.2f})" for k, v in sorted(rivals, key=lambda x: x[1]))
        )
    if neutral:
        lines.append(
            "  Transactional/cool relationships: "
            + ", ".join(f"{k} ({v:+.2f})" for k, v in neutral)
        )
    return "\nYOUR DOCUMENTED RELATIONSHIPS:\n" + "\n".join(lines) + "\n"


# ── voice corpus ──────────────────────────────────────────────────────────────

def match_voice_quotes(agent: "Agent", stimulus: dict) -> tuple[str | None, list[dict]]:
    """Select the most topically-relevant voice-corpus quotes for this actor.

    Returns ``(matched_topic, quotes[:3])`` or ``(None, [])`` when this actor
    has no corpus. Shared by the prompt block and ``evaluate`` (so the quotes
    that grounded a reaction can be surfaced as evidence receipts)."""
    corpus = stimulus.get("_voice_corpus", {}).get(agent.id, {})
    if not corpus:
        return None, []
    stim_text = (stimulus.get("text") or "").lower()
    matched_topic = None
    for topic in corpus.keys():
        if topic.replace("_", " ") in stim_text or any(
            w in stim_text for w in topic.split("_") if len(w) > 4
        ):
            matched_topic = topic
            break
    if not matched_topic:
        matched_topic = next(iter(corpus.keys()))
    return matched_topic, corpus.get(matched_topic, [])[:3]


def voice_corpus(agent: "Agent", stimulus: dict) -> str:
    matched_topic, quotes = match_voice_quotes(agent, stimulus)
    if not matched_topic or not quotes:
        return ""
    lines = [
        f"\nYOUR DOCUMENTED VOICE ON '{matched_topic.replace('_', ' ').upper()}'"
        " — match this tone and substance:"
    ]
    for q in quotes:
        date = q.get("date", "")
        qctx = q.get("context", "")
        lines.append(f'  • [{date} — {qctx}]: "{q["quote"]}"')
    lines.append(
        "  Your public_statement should reflect THIS speech pattern, "
        "not generic filler."
    )
    return "\n".join(lines) + "\n"


# ── situational blocks ────────────────────────────────────────────────────────

def external_pressure(agent: "Agent", stimulus: dict) -> str:
    """Inject external-pressure context when stimulus['external_pressure'] is set.

    Additive — does not change issuer or loyalty mechanics. The pressure actor
    is the manifest's ``pressure_entity_id``; alignment is the max of loyalty
    and documented relationship toward it, and the template chooses the tone.
    """
    if not stimulus.get("external_pressure"):
        return ""
    ctx = agent.vertical
    pressure_id = ctx.manifest.pressure_entity_id
    if not pressure_id:
        return ""
    loyalty = float(agent.loyalty_scores.get(pressure_id, 0.0))
    rel = float((agent.attributes or {}).get("relationships", {}).get(pressure_id, 0.0))
    return ctx.render_block(
        "external_pressure",
        agent_type=agent.type,
        agent=agent,
        pressure_display=ctx.issuers.display(pressure_id) or pressure_id,
        pressure_alignment=max(loyalty, rel),
    )


def stakes(agent: "Agent", stimulus: dict) -> str:
    """What this agent stands to gain or lose on THIS stimulus.

    The generic builder derives stake lines from the manifest's sensitivity
    rules, faction membership, and influence weight; verticals override the
    per-type ``stakes.j2`` for hand-tuned prose.
    """
    ctx = agent.vertical
    lines: list[str] = []

    for tag in derived_sensitivities(agent):
        lines.append(
            f"Your profile carries the flag '{tag.replace('-', ' ')}' — factor it into "
            "how much risk you can absorb on this event."
        )

    faction_attr = ctx.type_config(agent.type).faction_key
    if faction_attr:
        faction = (agent.attributes or {}).get(faction_attr)
        if faction:
            lines.append(
                f"You belong to the '{faction}' bloc — breaking ranks publicly costs "
                "you allies and leverage you cannot easily rebuild."
            )

    if agent.influence_weight >= 0.7:
        lines.append(
            f"Your reactions propagate widely (influence weight {agent.influence_weight:.2f}) — "
            "your framing choice is more consequential than your private sentiment."
        )

    concern = (agent.attributes or {}).get("primary_concern")
    if concern:
        lines.append(
            f"Your documented primary concern is {concern} — your base judges you "
            "first on whether you defended it here."
        )

    return ctx.render_block(
        "stakes",
        agent_type=agent.type,
        agent=agent,
        stimulus=stimulus,
        stake_lines=lines,
    )


def filtered_prior_context(agent: "Agent", stimulus: dict) -> str:
    """Compact prior-tier summary: the system line, this agent's own-faction
    line, and one rival line — instead of dumping every earlier reaction into
    every prompt (which homogenises reactions across the cascade)."""
    ctx = agent.vertical
    sections: list[str] = []

    tier_ids = sorted(ctx.tier_names)
    earlier = [t for t in tier_ids if t < agent.tier]
    if not earlier:
        return ""

    # System line: first line of the earliest tier's context.
    first_ctx = stimulus.get(f"_tier{earlier[0]:g}_context", "")
    if first_ctx:
        first_line = first_ctx.strip().splitlines()[0]
        sections.append(f"{ctx.tier_display(earlier[0])}: {first_line.strip()}")

    # Own-faction line + one rival line from any earlier tier.
    faction_attr = ctx.type_config(agent.type).faction_key
    my_faction = str((agent.attributes or {}).get(faction_attr, "")) if faction_attr else ""
    own_line = rival_line = None
    issuer_labels = [l for l in ctx.issuers.labels()]
    for t in earlier[1:] or earlier:
        blob = stimulus.get(f"_tier{t:g}_context", "")
        for line in blob.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            low = stripped.lower()
            if my_faction and own_line is None and my_faction.lower() in low:
                own_line = stripped
                continue
            if rival_line is None:
                for label in issuer_labels:
                    if label.lower() in low and (not my_faction or my_faction.lower() not in low):
                        rival_line = stripped
                        break
        if own_line and rival_line:
            break
    if own_line:
        sections.append(f"YOUR BLOC: {own_line}")
    if rival_line:
        sections.append(f"A RIVAL: {rival_line}")

    # For top-of-cascade observers: summarise volume of earlier tiers.
    if agent.tier >= (tier_ids[-1] if tier_ids else agent.tier) and len(earlier) > 2:
        for t in earlier[1:-1]:
            blob = stimulus.get(f"_tier{t:g}_context", "")
            if blob:
                lines = [l.strip() for l in blob.strip().splitlines() if l.strip()]
                if lines:
                    sections.append(
                        f"{ctx.tier_display(t)}: {len(lines)} reactions recorded "
                        f"(first: {lines[0][:120]})"
                    )

    if not sections:
        return ""
    return (
        "\nWHAT OTHER AGENTS HAVE ALREADY DECIDED (filtered for relevance to you):\n  "
        + "\n  ".join(sections)
        + "\n"
    )


# ── issuer role / task / scaffold ────────────────────────────────────────────

def issuer_role_and_task(
    agent: "Agent", stimulus: dict, issuer_id: str, am_i_issuer: bool
) -> tuple[str, str]:
    """(role_block, task_block) tailored to issuer vs reactor. Eliminates the
    'X opposes X's own announcement' failure mode."""
    issuer_display = agent.vertical.issuers.display(issuer_id) or issuer_id or "the issuing entity"
    if am_i_issuer:
        role_block = (
            "\n--- YOUR ROLE: ISSUER / DEFENDER ---\n"
            "YOU ISSUED THIS STIMULUS. Your task is NOT to react to it — your task is to\n"
            "explain, defend, frame, and rally support for the announcement you just made.\n"
            "Your 'action' should reflect HOW you are projecting this move: most likely\n"
            "'support' (confident defense), 'amplify' (push it harder), 'mobilise' (rally\n"
            "your base), or 'conditional' (you announced but left room to negotiate).\n"
            "DO NOT choose 'oppose' — you cannot oppose your own announcement.\n"
            "Your sentiment_delta is the boost or hit YOUR position takes from making this move.\n"
        )
        task_block = (
            "\n--- YOUR TASK ---\n"
            "You issued this announcement. Think as the issuer:\n"
            "  1. What is the strategic intent? Who is the intended audience?\n"
            "  2. What blowback do you anticipate, and how will you absorb it?\n"
            "  3. Which allies do you need to reassure, which rivals to provoke?\n"
            "  4. What is your follow-up move (next 72 hours)?\n"
            "  5. What is the public framing that minimises damage and maximises gain?\n"
        )
        return role_block, task_block

    role_block = ""
    if issuer_id:
        role_block = (
            "\n--- YOUR ROLE: REACTOR ---\n"
            f"This announcement was issued by {issuer_display}. You are not the issuer; "
            "you are reacting based on your interests, affiliations, and base.\n"
        )

    questions = scaffold_questions(agent, issuer_display)
    scaffold_lines = "\n".join(f"  {i}. {q}" for i, q in enumerate(questions, 1))
    task_block = (
        "\n--- YOUR TASK ---\n"
        "Think as the specific actor you are. Reason through the questions "
        "below — but DO NOT copy them into your output. Your thought_chain should be "
        "concrete, specific to THIS stimulus and YOUR situation, not a restatement of "
        "these prompts.\n"
        f"{scaffold_lines}\n"
    )
    return role_block, task_block


def scaffold_questions(agent: "Agent", issuer_display: str) -> list[str]:
    """Reasoning-scaffold questions from the vertical's scaffold template
    (one per line), capped at 4, closed with the coherence prompt."""
    raw = agent.vertical.render_block(
        "scaffold",
        agent_type=agent.type,
        agent=agent,
        issuer_display=issuer_display,
    )
    questions = [line.strip() for line in raw.splitlines() if line.strip()][:4]
    questions.append(
        "What did you say in your last reaction (if any) — your position here must be "
        "coherent with positions you have already taken."
    )
    return questions


def fault_line_instruction(agent: "Agent") -> str:
    policy = agent.vertical.type_config(agent.type).fault_line_policy
    return agent.vertical.render_block(
        "fault_line", agent_type=agent.type, agent=agent, policy=policy
    )


def response_contract(agent: "Agent") -> str:
    return agent.vertical.render_block(
        "response_contract",
        agent_type=agent.type,
        agent=agent,
        actions=agent.vertical.manifest.actions,
        fault_line_instruction=fault_line_instruction(agent),
    )


# ── misc ──────────────────────────────────────────────────────────────────────

def belief_hint(stimulus: dict) -> str:
    """Surface a belief-misalignment hint attached during a regeneration attempt."""
    hint = stimulus.get("_belief_hint")
    if not hint:
        return ""
    return (
        "\n--- BELIEF ALIGNMENT FEEDBACK (your previous response contradicted your documented record) ---\n"
        f"  {hint}\n"
        "  Reconsider your reaction in light of the above. Stay true to your actual public positions.\n"
    )


def memory_block(agent: "Agent") -> str:
    history = load_memory(agent.id)
    if not history:
        return ""
    mem_lines = [
        f"  - '{h['stimulus']}' → you chose to {h['action']} "
        f"(Δ sentiment {h['sentiment_delta']:+.3f}"
        + (f", fault line: {h['fault_line']}" if h.get("fault_line") else "")
        + ")"
        for h in history[-3:]
    ]
    return (
        "\nYOUR REACTION HISTORY (last stimuli you evaluated — use for consistency):\n"
        + "\n".join(mem_lines) + "\n"
    )
