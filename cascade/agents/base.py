"""The generic simulation Agent.

Carries the mechanics — prompt assembly order, reaction parsing, loyalty/rebel
constraint gates, confidence scoring, sentiment bookkeeping — while all
domain language comes from the vertical's templates via ``blocks``.

An Agent is constructed from a seed dict (the shared envelope: id, tier, type,
name, attributes, sensitivity_tags, loyalty_scores, rebel_tendency,
current_sentiment, influence_edges, influence_weight, historical_profile,
behavioral_traits) plus the active ``VerticalContext``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

from ..llm.json_parser import parse_llm_json
from . import blocks

if TYPE_CHECKING:
    from ..vertical.context import VerticalContext


def _soft_saturate(x: float) -> float:
    """Soft saturation toward ±1.0 via tanh. See propagation._soft_saturate."""
    return math.tanh(x)


_NEGATIVE_SIGNALS = (
    "harm", "oppose", "against", "wrong", "fail", "reject",
    "unacceptable", "disappoint", "bad", "damage", "hurt", "crisis",
)


@dataclass
class Agent:
    id: str
    tier: float
    type: str
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    sensitivity_tags: list[str] = field(default_factory=list)
    loyalty_scores: dict[str, float] = field(default_factory=dict)
    rebel_tendency: float = 0.1
    current_sentiment: float = 0.0
    influence_edges: list[str] = field(default_factory=list)
    influence_weight: float = 0.5
    historical_profile: str = ""
    behavioral_traits: list[str] = field(default_factory=list)
    # Set to False in seed to exclude from simulation runs without deleting the agent.
    simulation_active: bool = True
    # The active vertical — attached by from_dict; required for prompt building.
    vertical: "VerticalContext | None" = field(default=None, repr=False, compare=False)

    # ── prompt assembly ───────────────────────────────────────────────────────

    def build_evaluation_prompt(self, stimulus: dict, web_context: str = "") -> str:
        ctx = self.vertical
        if ctx is None:
            raise RuntimeError(f"Agent {self.id} has no vertical context attached")

        issuer_id = stimulus.get("_issuing_entity_id") or ctx.issuers.resolve(
            stimulus.get("issuing_entity", "")
        )
        am_i_issuer = self._is_issuer(issuer_id)

        master_frame = ctx.render_block(
            "master_frame",
            agent_type=self.type,
            agent=self,
            type_display=ctx.type_config(self.type).display_name or self.type,
            tier_display=ctx.tier_display(self.tier),
        )
        identity_block = blocks.identity(self)
        affiliation_block = blocks.affiliations(self)

        derived = blocks.derived_sensitivities(self)
        all_sensitivities = list(self.sensitivity_tags) + derived
        sensitivity_block = (
            f"Your sensitivity issues: {', '.join(all_sensitivities) or 'none'}\n"
        )

        disposition_block = blocks.disposition(self)

        lenses_block = ""
        if self.behavioral_traits:
            lenses_block = (
                "\nYOUR WORLDVIEW LENSES (how you tend to SEE events — these are NOT labels "
                "to copy into your output. Reason through them, don't restate them):\n  "
                + ", ".join(self.behavioral_traits)
                + "\n"
            )

        profile_block = ""
        if self.historical_profile:
            profile_block = f"\nYOUR HISTORICAL PROFILE & CHARACTER:\n{self.historical_profile}\n"

        relationships_block = blocks.relationships(self)
        voice_block = blocks.voice_corpus(self, stimulus)

        # Shared event briefing — fetched once for all agents
        event_brief_block = ""
        event_briefing = stimulus.get("_event_web_context", "")
        if event_briefing:
            event_brief_block = (
                "\nEVENT BACKGROUND BRIEFING (shared context — the broader situation "
                "around this event; applies to all actors, not just you):\n"
                f"{event_briefing}\n"
            )

        web_block = ""
        if web_context:
            web_block = f"\nCURRENT REAL-WORLD CONTEXT (from live search):\n{web_context}\n"

        memory_block = blocks.memory_block(self)
        prior_context_block = blocks.filtered_prior_context(self, stimulus)

        # Intra-tier faction visibility: same-faction peers who already spoke this round
        peer_block = ""
        raw_peer = stimulus.get("_peer_context", "")
        if raw_peer:
            peer_block = (
                "\nWHAT YOUR SAME-FACTION PEERS HAVE ALREADY SAID THIS ROUND "
                "(you may align, qualify, or break ranks — but acknowledge the dynamic):\n"
                + raw_peer + "\n"
            )

        # Faction negotiation: rivals' round-1 positions (when enabled)
        rival_block = ""
        raw_rival = stimulus.get("_rival_context", "")
        if raw_rival:
            rival_block = (
                "\nRIVAL FACTIONS HAVE NOW SPOKEN — REVISE YOUR POSITION IF NEEDED "
                "(you may hold firm, sharpen the contrast, or soften):\n"
                + raw_rival + "\n"
            )

        issuer_role_block, task_block = blocks.issuer_role_and_task(
            self, stimulus, issuer_id, am_i_issuer
        )
        pressure_block = blocks.external_pressure(self, stimulus)
        stakes_block = blocks.stakes(self, stimulus)

        return (
            f"{master_frame}"
            f"{identity_block}"
            f"{sensitivity_block}"
            f"{disposition_block}"
            f"{affiliation_block}"
            f"{profile_block}"
            f"{relationships_block}"
            f"{voice_block}"
            f"{lenses_block}"
            f"{event_brief_block}"
            f"{web_block}"
            f"{memory_block}"
            f"{prior_context_block}"
            f"{peer_block}"
            f"{rival_block}"
            f"{pressure_block}"
            f"{stakes_block}"
            f"{blocks.belief_hint(stimulus)}"
            f"{issuer_role_block}"
            "\n--- STIMULUS ---\n"
            f"  Type: {stimulus.get('type', 'policy')}\n"
            f"  Issued by: {stimulus.get('issuing_entity', 'unknown')}"
            f"{' (THIS IS YOU)' if am_i_issuer else ''}\n"
            f"  Scope: {stimulus.get('scope', 'SYSTEM_WIDE')}\n"
            f"  Statement: {stimulus.get('text', '')}\n"
            + (
                f"  Background: {stimulus['scenario_context']}\n"
                if stimulus.get("scenario_context") else ""
            )
            + f"{task_block}"
            + blocks.response_contract(self)
        )

    # ── helpers ───────────────────────────────────────────────────────────────

    def _is_issuer(self, issuer_id: str) -> bool:
        """True if THIS agent is the entity that issued the stimulus."""
        if not issuer_id:
            return False
        if self.id == issuer_id:
            return True
        # A leader-figure whose faction is the issuer also "owns" the announcement:
        # attributes.is_leader_of names the issuing entity's canonical id.
        leader_of = (self.attributes.get("is_leader_of") or "").strip()
        return bool(leader_of) and leader_of == issuer_id

    # ── evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, stimulus: dict, llm_response: str, web_context: str = "") -> dict:
        t_start = time.time()
        ctx = self.vertical
        try:
            result = parse_llm_json(llm_response)
        except Exception:
            # Parse failure: produce a benign, internally-flagged record. The
            # `_parse_failed` flag lets the report builder filter these out so
            # they never appear in customer-facing exports. Intensity 0.0 (not
            # 0.1) ensures they don't pollute aggregate sentiment buckets.
            result = {
                "sentiment_delta": 0.0,
                "intensity": 0.0,
                "action": "silent",
                "reason": "",
                "fault_line": None,
                "internal_conflict": None,
                "public_statement": "",
                "thought_chain": [],
                "_parse_failed": True,
            }

        result["agent_id"] = self.id
        result["agent_name"] = self.name
        result["agent_type"] = self.type
        result["tier"] = self.tier
        result["pre_sentiment"] = self.current_sentiment
        result["web_context_used"] = bool(web_context)
        result["eval_ms"] = int((time.time() - t_start) * 1000)
        result["constraint_applied"] = None
        result["rebel_tendency"] = self.rebel_tendency

        # Vertical-declared reporting context: copy named attributes (and the
        # faction, if this type declares one) onto the reaction dict.
        if ctx is not None:
            type_cfg = ctx.type_config(self.type)
            for attr in type_cfg.reaction_context_attrs:
                result[attr] = self.attributes.get(attr, "")
            if type_cfg.faction_key:
                result["faction"] = self.attributes.get(type_cfg.faction_key, "")

        # Ensure thought_chain is always a list
        if not isinstance(result.get("thought_chain"), list):
            result["thought_chain"] = [result.get("reason", "No reasoning provided.")]

        # Null out fault_line values that are buzzwords, not real cleavages.
        # The prompt already bans these; this is a cheap post-filter so they
        # never surface in report aggregation.
        banned = ctx.manifest.fault_line_banned_tokens if ctx else []
        fl = (result.get("fault_line") or "").upper()
        if fl and any(bw in fl for bw in banned):
            result["fault_line"] = None

        # Per-type fault-line policy gates (mechanical, after the prompt-level
        # instruction): "defect_only" types null the field unless they broke
        # ranks; "high_intensity" types null it on weak reactions.
        if ctx is not None:
            policy = ctx.type_config(self.type).fault_line_policy
            if policy == "defect_only" and result.get("action") not in ("defect", "mobilise"):
                result["fault_line"] = None
            elif policy == "high_intensity" and float(result.get("intensity", 0.0)) < 0.5:
                result["fault_line"] = None

        result = self._apply_constraints(result, stimulus)

        delta = float(result.get("sentiment_delta", 0.0))
        delta = max(-1.0, min(1.0, delta))
        # Soft-saturate via tanh so accumulating deltas don't pin sentiment at ±1.0
        self.current_sentiment = _soft_saturate(self.current_sentiment + delta)
        result["post_sentiment"] = self.current_sentiment
        result["sentiment_delta"] = delta

        # Evidence receipts: record the verbatim quotes (if any) that grounded
        # this reaction so fault lines / recommendations can cite the actor's
        # own documented words. Sparse — only actors with a voice corpus.
        _voice_topic, _voice_quotes = blocks.match_voice_quotes(self, stimulus)
        if _voice_quotes:
            result["voice_topic"] = _voice_topic
            result["voice_quotes"] = _voice_quotes

        # Confidence score — lets reviewers spot which reactions to trust vs
        # which to verify.
        result["confidence"] = self._compute_confidence(result, web_context)
        return result

    def _compute_confidence(self, result: dict, web_context: str) -> float:
        """Heuristic 0.0-1.0 confidence in this reaction, designed to vary
        meaningfully across agents rather than converge on a constant.

        Signals that genuinely differ per reaction:
          - Grounding quality  (do we have dated, non-encyclopedia sources?)
          - Output richness    (thought_chain depth; public_statement specificity)
          - Constraint status  (was the LLM overridden by a mechanical rule?)
          - Belief validation  (did the validator actually run and approve?)
          - Parse failure      (immediate 0.0)
        """
        if result.get("_parse_failed"):
            return 0.0

        score = 0.5

        # --- Grounding quality (0–0.20) ----------------------------------------
        sources = result.get("sources") or []
        dated_sources = [s for s in sources if s.get("date")]
        non_wiki = [s for s in sources if s.get("source", "").lower() != "wikipedia"]
        if dated_sources and non_wiki:
            score += 0.20   # grounded with real, dateable news sources
        elif web_context and sources:
            score += 0.10   # web search ran but sources are weak/undated
        elif web_context:
            score += 0.05   # web context injected but no structured sources

        # --- Output richness (0–0.20) -------------------------------------------
        tc = result.get("thought_chain") or []
        substantive_steps = [s for s in tc if isinstance(s, str) and len(s.strip()) > 25]
        if len(substantive_steps) >= 4:
            score += 0.10
        elif len(substantive_steps) >= 2:
            score += 0.05

        ps = (result.get("public_statement") or "").strip()
        if len(ps) >= 80:
            score += 0.10
        elif ps:
            score += 0.03
        else:
            score -= 0.10   # missing public statement is a quality signal

        # --- Constraint / alignment penalties -----------------------------------
        if result.get("constraint_applied"):
            score -= 0.10   # LLM signal was mechanically overridden

        ba = result.get("belief_alignment") or {}
        explanation = ba.get("explanation", "not_checked")
        if ba.get("aligned") and explanation != "not_checked":
            score += 0.05   # validator actually ran and approved
        if ba.get("regenerated"):
            score -= 0.05   # first-pass was misaligned — regen was needed

        return round(max(0.0, min(1.0, score)), 3)

    def _apply_constraints(self, result: dict, stimulus: dict) -> dict:
        """Mechanical constraint gate — LLM output is advisory; loyalty and
        rebel_tendency hard-gate certain actions. Mutates and returns `result`.

        Key principle: low rebel_tendency only suppresses opposition to entities
        the agent is ACTUALLY LOYAL to. A loyalist should still openly oppose an
        actor they owe nothing to — they're not rebelling against anyone.

        Constraint strings on result["constraint_applied"] are CUSTOMER-FACING
        (they appear in exports). Write them as analytical findings, not raw
        mechanical assertions.
        """
        ctx = self.vertical
        action = result.get("action", "silent")
        issuer_id = stimulus.get("_issuing_entity_id") or stimulus.get("issuing_entity", "")
        issuer_display = (
            (ctx.issuers.display(issuer_id) if ctx else "") or "the issuing entity"
        )

        # If THIS agent is the issuer, none of the loyalty/rebel constraints
        # apply — the issuer cannot be forced silent on its own announcement.
        if self._is_issuer(issuer_id):
            if action in ("oppose", "defect"):
                action = "conditional"
                result["constraint_applied"] = (
                    "Issuer of the stimulus — defending and framing the announcement "
                    "rather than opposing it."
                )
            result["action"] = action
            return result

        loyalty_to_issuer = self._effective_loyalty_to(issuer_id)

        if loyalty_to_issuer >= 0.75 and action == "defect":
            action = "conditional"
            result["constraint_applied"] = (
                f"Strong alignment with {issuer_display} makes outright defection "
                "unlikely; expect public hedging with private reservations."
            )
            if not result.get("internal_conflict"):
                result["internal_conflict"] = (
                    "Privately opposes but publicly hedging to preserve alignment discipline."
                )
            ps = (result.get("public_statement") or "").lower()
            if any(w in ps for w in _NEGATIVE_SIGNALS):
                result["public_statement"] = (
                    "I have shared my concerns through the appropriate internal channels "
                    "and will await the leadership's considered position on this matter."
                )
                result["_statement_sanitised"] = True

        # Only force silent when the agent is genuinely loyal to the issuer
        # AND lacks the rebel disposition to break ranks. Default loyalty of
        # 0.3 for unknown issuers is NOT high enough to trigger suppression.
        elif (
            self.rebel_tendency < 0.15
            and action in ("defect", "oppose")
            and loyalty_to_issuer >= 0.5
            and issuer_id
        ):
            action = "silent"
            result["constraint_applied"] = (
                f"Likely to remain publicly silent: established alignment with "
                f"{issuer_display} makes open opposition costly. Private disagreement "
                "and backchannel pressure remain possible."
            )
            # Move the LLM's real view into internal_conflict before overwriting
            # the public statement — it becomes the latent dissent signal the
            # report aggregates.
            llm_statement = (result.get("public_statement") or "").strip()
            existing_conflict = (result.get("internal_conflict") or "").strip()
            if llm_statement and not existing_conflict:
                result["internal_conflict"] = llm_statement
            elif not existing_conflict:
                result["internal_conflict"] = (
                    "Privately opposed but maintaining public silence to preserve alignment."
                )
            result["public_statement"] = (
                "I stand with our leadership and trust that the collective judgment "
                "of our side will guide the right decision on this matter."
            )
            result["_statement_sanitised"] = True

        elif self.rebel_tendency >= 0.8 and action == "support" and loyalty_to_issuer < 0.5:
            action = "conditional"
            result["constraint_applied"] = (
                f"Public support for {issuer_display} is unlikely from this actor — "
                "expect conditional, qualified language rather than full endorsement."
            )

        result["action"] = action
        return result

    def _effective_loyalty_to(self, issuer_id: str) -> float:
        """Explicit loyalty, plus inherited allegiance for declared issuer
        parents: agents whose id starts with a configured prefix treat their
        self-loyalty as loyalty to that issuer (a subsidiary cannot publicly
        oppose its parent without burning it)."""
        explicit = float(self.loyalty_scores.get(issuer_id, 0.3))
        parents = self.vertical.manifest.issuer_parents if self.vertical else {}
        for prefix in parents.get(issuer_id, []):
            if self.id.startswith(prefix):
                explicit = max(explicit, float(self.loyalty_scores.get(self.id, 0.0)))
                explicit = max(explicit, float(self.loyalty_scores.get(prefix, 0.0)))
        return explicit

    @classmethod
    def from_dict(cls, data: dict, vertical: "VerticalContext | None" = None) -> "Agent":
        return cls(
            id=data["id"],
            tier=float(data["tier"]),
            type=data["type"],
            name=data["name"],
            attributes=data.get("attributes", {}),
            sensitivity_tags=data.get("sensitivity_tags", []),
            loyalty_scores=data.get("loyalty_scores", {}),
            rebel_tendency=float(data.get("rebel_tendency", 0.1)),
            current_sentiment=float(data.get("current_sentiment", 0.0)),
            influence_edges=data.get("influence_edges", []),
            influence_weight=float(data.get("influence_weight", 0.5)),
            historical_profile=data.get("historical_profile", ""),
            behavioral_traits=data.get("behavioral_traits", []),
            simulation_active=data.get("simulation_active", True),
            vertical=vertical,
        )
