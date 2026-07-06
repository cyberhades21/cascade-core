"""Anomaly extraction — non-obvious signals only the cascade reveals.

Built-in detectors (generic, label-free):
  (a) segment_outlier   — segments diverging from the run median (robust MAD z)
  (b) cross_pressure    — actors whose action contradicts their dominant loyalty
  (c) latent_dissent    — internal_conflict counts rolled up by faction
  (d) suppressed_shift  — publicly-constrained actors with a large private drop

Verticals add domain detectors via the manifest's ``extra_detectors_module``:
a dotted module path exposing ``detect(reactions, report_parts, ctx) -> list[dict]``
where each dict is ``{"kind", "text", ...fields}``. Fork-side detectors run
after the built-ins and are truncated into the same capped list.
"""

from __future__ import annotations

import importlib

from ..ml.stats import segment_outliers

# Absolute-divergence floor: if the run's segment sentiment is essentially flat
# (all segments near zero), relative outlier detection would still flag the
# "most extreme" segment even when nothing actually moved.
_OUTLIER_ABS_FLOOR = 0.15


def _rec(kind: str, text: str, **fields) -> dict:
    return {"kind": kind, "text": text, **fields}


def _segment_outlier_anomalies(segment_heatmap: list[dict]) -> list[dict]:
    """(a) Segment outliers — distribution-aware (median + MAD modified z-score)
    rather than a fixed divergence cut. Falls back to a fixed threshold when
    numpy is unavailable or the sample is too small."""
    out: list[dict] = []
    sentiments = [d["sentiment"] for d in (segment_heatmap or [])]
    max_abs = max((abs(s) for s in sentiments), default=0.0)
    if max_abs < _OUTLIER_ABS_FLOOR:
        return out

    flagged = segment_outliers(segment_heatmap or [])
    if flagged:
        for d in flagged[:3]:
            direction = "positive outlier" if d["direction"] == "positive" else "negative outlier"
            text = (
                f"SEGMENT OUTLIER — {d['name']} is a {direction} ({d['sentiment']:+.2f}, "
                f"{abs(d['z']):.1f} MAD from the run median {d['median']:+.2f}) — "
                f"local conditions diverge sharply from the rest of the network."
            )
            out.append(_rec(
                "segment_outlier", text,
                segment_id=d.get("segment_id", d["name"]),
                metrics={"sentiment": d["sentiment"], "z": d["z"], "median": d["median"], "direction": direction},
            ))
        return out

    # Fallback: fixed-threshold scan (numpy missing or sample < 4).
    if sentiments:
        sorted_s = sorted(sentiments)
        median = sorted_s[len(sorted_s) // 2]
        for d in segment_heatmap:
            divergence = d["sentiment"] - median
            if abs(divergence) > 0.55:
                direction = "positive outlier" if divergence > 0 else "negative outlier"
                text = (
                    f"SEGMENT OUTLIER — {d['name']} is a {direction} ({d['sentiment']:+.2f} vs the run "
                    f"median {median:+.2f}) — local conditions diverge sharply from the rest of the network."
                )
                out.append(_rec(
                    "segment_outlier", text,
                    segment_id=d.get("segment_id", d["name"]),
                    metrics={"sentiment": d["sentiment"], "divergence": divergence, "median": median, "direction": direction},
                ))
                if len(out) >= 3:
                    break
    return out


def _is_genuinely_cross_pressured(rxn: dict) -> bool:
    """Cross-pressure = loyalty vs action mismatch, not a mere private nuance."""
    if not rxn.get("internal_conflict"):
        return False
    action = rxn.get("action", "silent")
    ls = rxn.get("loyalty_scores") or {}
    top_loyalty = max(ls.values()) if ls else 0.5
    if top_loyalty >= 0.6 and action in ("oppose", "defect", "mobilise"):
        return True
    if top_loyalty <= 0.3 and action in ("support", "amplify"):
        return True
    if rxn.get("_statement_sanitised") or rxn.get("constraint_applied"):
        return True
    return False


def _cross_pressure_anomalies(all_reactions: list[dict]) -> list[dict]:
    """(b) Cross-pressured individual actors — high intensity AND an action that
    genuinely contradicts their dominant loyalty. Aggregate roll-ups excluded."""
    out: list[dict] = []
    cross_pressured = [
        r for r in all_reactions
        if not r.get("aggregated_from")
        and r.get("intensity", 0) > 0.6
        and _is_genuinely_cross_pressured(r)
    ]
    cross_pressured.sort(key=lambda r: r.get("intensity", 0), reverse=True)
    for r in cross_pressured[:3]:
        raw_conflict = str(r["internal_conflict"])
        if len(raw_conflict) > 280:
            truncated = raw_conflict[:280]
            last_period = max(truncated.rfind('. '), truncated.rfind('? '), truncated.rfind('! '))
            conflict = truncated[:last_period + 1] if last_period > 80 else truncated.rstrip() + '…'
        else:
            conflict = raw_conflict
        unit = r.get("faction") or r.get("agent_name", "")
        text = f"CROSS-PRESSURE — {r['agent_name']} ({unit}) is cross-pressured — {conflict}"
        out.append(_rec(
            "cross_pressure", text,
            agent_id=r.get("agent_id", ""),
            metrics={"intensity": r.get("intensity", 0), "action": r.get("action"), "unit": unit},
        ))
    return out


def _latent_dissent_anomalies(all_reactions: list[dict]) -> list[dict]:
    """(c) Latent dissent — roll up internal_conflict counts by faction."""
    out: list[dict] = []
    conflict_counts: dict[str, int] = {}
    rebel_pressure: dict[str, float] = {}
    for r in all_reactions:
        if r.get("internal_conflict") and not r.get("aggregated_from"):
            faction = r.get("faction", "")
            if not faction:
                continue
            conflict_counts[faction] = conflict_counts.get(faction, 0) + 1
            rebel_w = float(r.get("rebel_tendency", 0.1))
            rebel_pressure[faction] = rebel_pressure.get(faction, 0.0) + rebel_w

    ranked = sorted(conflict_counts.items(), key=lambda x: -x[1])
    for faction, count in ranked[:2]:
        if count >= 3:
            pressure = rebel_pressure.get(faction, 0.0)
            risk = "high" if pressure >= 1.0 else "moderate"
            text = (
                f"LATENT DISSENT — {count} '{faction}' members privately conflicted on this stimulus "
                f"(rebel-weighted pressure: {pressure:.2f}, {risk} risk). "
                f"Defections or backchannel leaks possible if the stimulus persists."
            )
            out.append(_rec(
                "latent_dissent", text,
                faction=faction,
                metrics={"conflict_count": count, "rebel_pressure": round(pressure, 3), "risk": risk},
            ))
    return out


def _suppressed_shift_anomalies(all_reactions: list[dict]) -> list[dict]:
    """(d) Publicly-aligned but privately-shifting (constraint applied AND a
    large pre→post sentiment drop)."""
    out: list[dict] = []
    suppressed = [
        r for r in all_reactions
        if r.get("constraint_applied")
        and (r.get("pre_sentiment", 0) - r.get("post_sentiment", 0)) > 0.4
    ]
    for r in suppressed[:2]:
        text = (
            f"SUPPRESSED SHIFT — {r['agent_name']} is publicly silent but sentiment dropped "
            f"{r['pre_sentiment']:+.2f} → {r['post_sentiment']:+.2f}; watch for backchannel pressure."
        )
        out.append(_rec(
            "suppressed_shift", text,
            agent_id=r.get("agent_id", ""),
            metrics={"pre_sentiment": r.get("pre_sentiment", 0), "post_sentiment": r.get("post_sentiment", 0)},
        ))
    return out


def extract_anomalies_structured(
    all_reactions: list[dict],
    segment_heatmap: list[dict],
    ctx=None,
) -> list[dict]:
    """Run the built-in detectors plus any vertical-supplied extras.
    Returns structured dicts {"kind", "text", ...}, capped at 8."""
    insights: list[dict] = []
    insights += _segment_outlier_anomalies(segment_heatmap)
    insights += _cross_pressure_anomalies(all_reactions)
    insights += _latent_dissent_anomalies(all_reactions)
    insights += _suppressed_shift_anomalies(all_reactions)

    # Vertical-supplied detectors (fork extension point).
    module_path = getattr(getattr(ctx, "manifest", None), "extra_detectors_module", "") if ctx else ""
    if module_path:
        try:
            mod = importlib.import_module(module_path)
            extra = mod.detect(all_reactions, {"segment_heatmap": segment_heatmap}, ctx)
            insights += [e for e in (extra or []) if isinstance(e, dict) and e.get("text")]
        except Exception:
            pass  # extension failures never break the report

    return insights[:8]


def extract_anomalies(all_reactions: list[dict], segment_heatmap: list[dict], ctx=None) -> list[str]:
    """Flat-string view of extract_anomalies_structured (feeds LLM prompts)."""
    return [r["text"] for r in extract_anomalies_structured(all_reactions, segment_heatmap, ctx)]
