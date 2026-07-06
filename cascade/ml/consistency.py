"""
Self-consistency outlier detection (label-free).

Catches LLM-hallucinated extremes by asking a purely statistical question: is
this reaction's sentiment_delta / intensity an outlier given (a) how THIS agent
has reacted in the past and (b) how its same-type cohort is reacting in THIS run?

Uses the robust Iglewicz-Hoaglin modified z-score (median + MAD) rather than
mean/std because the samples are tiny (<=10 own-history points) and the very
values we want to catch — hallucinated extremes — are exactly the contamination
that wrecks mean/std. No ground-truth labels are required: the agent's own
history is the reference.

All functions are exception-safe and return neutral values (z=0.0, not an
outlier) when numpy is unavailable or the sample is too small/degenerate.
"""

from __future__ import annotations

try:
    import numpy as np
    _HAVE_NUMPY = True
except Exception:  # pragma: no cover - numpy is a hard dep, but degrade safely
    _HAVE_NUMPY = False

# Iglewicz-Hoaglin constant: 0.6745 = Phi^-1(0.75), scales MAD to be a
# consistent estimator of std for normally distributed data.
_MAD_SCALE = 0.6745

# |modified z| at/above this is flagged. 3.5 is the Iglewicz-Hoaglin
# recommendation for labelling potential outliers.
OUTLIER_Z = 3.5

# Minimum sample size before a z-score is meaningful.
_MIN_SAMPLE = 3


def modified_zscore(x: float, sample: list[float]) -> float:
    """Robust modified z-score of ``x`` against ``sample`` (median + MAD).

    Returns 0.0 when numpy is unavailable, the sample is smaller than
    ``_MIN_SAMPLE``, or the distribution is degenerate (median == x with zero
    spread). Falls back to a std-based z-score if the MAD is zero but the
    standard deviation is not (handles samples with a few identical values).
    """
    if not _HAVE_NUMPY:
        return 0.0
    try:
        arr = np.asarray([float(v) for v in sample], dtype=float)
    except Exception:
        return 0.0
    if arr.size < _MIN_SAMPLE:
        return 0.0

    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    if mad > 0.0:
        return float(_MAD_SCALE * (float(x) - median) / mad)

    # MAD degenerate (>=50% of points identical). Fall back to std-z.
    std = float(np.std(arr))
    if std > 0.0:
        mean = float(np.mean(arr))
        return float((float(x) - mean) / std)

    # Fully degenerate sample (all identical). Any deviation is "far", but we
    # have no scale to quantify it — report 0.0 rather than inventing a number.
    return 0.0


def _blended_z(value: float,
               own_sample: list[float],
               cohort_sample: list[float],
               own_weight: float) -> tuple[float, str]:
    """Blend own-history z and cohort z by ``own_weight`` when both exist.

    Returns ``(z, basis)`` where basis is "own", "cohort", "both", or "none".
    Own history is the higher-signal reference, so when only one is available we
    use it directly; when both are available we weight own history more.
    """
    own_n = len([v for v in own_sample]) if own_sample else 0
    coh_n = len([v for v in cohort_sample]) if cohort_sample else 0

    own_ok = own_n >= _MIN_SAMPLE
    coh_ok = coh_n >= _MIN_SAMPLE

    if own_ok and coh_ok:
        z_own = modified_zscore(value, own_sample)
        z_coh = modified_zscore(value, cohort_sample)
        w = max(0.0, min(1.0, float(own_weight)))
        return (w * z_own + (1.0 - w) * z_coh, "both")
    if own_ok:
        return (modified_zscore(value, own_sample), "own")
    if coh_ok:
        return (modified_zscore(value, cohort_sample), "cohort")
    return (0.0, "none")


def flag_reaction(reaction: dict,
                  own_history: list[dict],
                  cohort_reactions: list[dict],
                  *,
                  own_weight: float = 0.6) -> dict:
    """Score a reaction's statistical typicality and flag hallucinated extremes.

    Computes a robust modified z-score for both ``sentiment_delta`` and
    ``intensity`` against the agent's own last-N reactions and its same-type
    cohort in the current run.

    Returns a dict::

        {
          "sentiment_z": float,    # signed blended z for sentiment_delta
          "intensity_z": float,    # signed blended z for intensity
          "basis": str,            # "own" | "cohort" | "both" | "none"
          "is_outlier": bool,      # max(|sent_z|, |int_z|) >= OUTLIER_Z
          "consistency": float,    # 1.0 (typical) .. 0.0 (extreme), clipped
        }

    Never raises: on any failure it returns a neutral, non-outlier score.
    """
    neutral = {
        "sentiment_z": 0.0,
        "intensity_z": 0.0,
        "basis": "none",
        "is_outlier": False,
        "consistency": 1.0,
    }
    if not _HAVE_NUMPY:
        return neutral
    try:
        sent_val = float(reaction.get("sentiment_delta", 0.0))
        int_val = float(reaction.get("intensity", 0.0))

        own_sent = [float(h["sentiment_delta"]) for h in own_history
                    if h.get("sentiment_delta") is not None]
        own_int = [float(h["intensity"]) for h in own_history
                   if h.get("intensity") is not None]
        coh_sent = [float(r["sentiment_delta"]) for r in cohort_reactions
                    if r.get("sentiment_delta") is not None]
        coh_int = [float(r["intensity"]) for r in cohort_reactions
                   if r.get("intensity") is not None]

        sent_z, sent_basis = _blended_z(sent_val, own_sent, coh_sent, own_weight)
        int_z, int_basis = _blended_z(int_val, own_int, coh_int, own_weight)

        # Prefer the richer basis label for reporting.
        basis = sent_basis if sent_basis != "none" else int_basis

        max_abs_z = max(abs(sent_z), abs(int_z))
        is_outlier = max_abs_z >= OUTLIER_Z
        # consistency decays smoothly from 1.0 toward 0.0 as |z| grows past the
        # threshold. At |z| == OUTLIER_Z this is 0.5.
        consistency = 1.0 / (1.0 + max_abs_z / OUTLIER_Z)
        consistency = max(0.0, min(1.0, consistency))

        return {
            "sentiment_z": round(sent_z, 3),
            "intensity_z": round(int_z, 3),
            "basis": basis,
            "is_outlier": bool(is_outlier),
            "consistency": round(consistency, 3),
        }
    except Exception:
        return neutral
