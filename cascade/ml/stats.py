"""
Robust distribution-aware outlier statistics (label-free).

Replaces fixed-threshold anomaly tests (e.g. "divergence > 0.55 from the median")
with a method that adapts to the actual spread of each run: the robust modified
z-score (median + MAD). A 0.4 divergence is a real outlier in a calm run but pure
noise in a polarised one — a fixed cut cannot tell the difference; a MAD-based
z-score can.

Pure-numpy, deterministic (no RNG), and exception-safe: every function degrades
to an empty/neutral result when numpy is unavailable or the input is too small.
"""

from __future__ import annotations

try:
    import numpy as np
    _HAVE_NUMPY = True
except Exception:  # pragma: no cover
    _HAVE_NUMPY = False

_MAD_SCALE = 0.6745
_MIN_SAMPLE = 4  # need a few segments before a spread estimate is meaningful


def mad_modified_z(values: list[float]) -> tuple[list[float], float, float]:
    """Return ``(per_value_modified_z, median, mad)`` for ``values``.

    Falls back to a std-based z-score per value if the MAD is zero but the
    standard deviation is not. Returns ``([], 0.0, 0.0)`` when numpy is
    unavailable or the sample is smaller than ``_MIN_SAMPLE``.
    """
    if not _HAVE_NUMPY:
        return ([], 0.0, 0.0)
    try:
        arr = np.asarray([float(v) for v in values], dtype=float)
    except Exception:
        return ([], 0.0, 0.0)
    if arr.size < _MIN_SAMPLE:
        return ([], 0.0, 0.0)

    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    if mad > 0.0:
        zs = [float(_MAD_SCALE * (v - median) / mad) for v in arr]
        return (zs, median, mad)

    std = float(np.std(arr))
    if std > 0.0:
        mean = float(np.mean(arr))
        zs = [float((v - mean) / std) for v in arr]
        return (zs, median, mad)

    return ([0.0] * int(arr.size), median, mad)


def segment_outliers(heatmap: list[dict], z_thresh: float = 3.5) -> list[dict]:
    """Flag segments whose sentiment is a robust statistical outlier.

    ``heatmap`` is a list of dicts each carrying at least ``name`` and
    ``sentiment``. Returns a list of flagged dicts annotated with::

        {**segment, "z": float, "direction": "positive"|"negative",
         "median": float, "mad": float}

    sorted by ``|z|`` descending. Returns ``[]`` when numpy is unavailable, the
    sample is too small, or nothing crosses ``z_thresh`` — callers should fall
    back to their prior behaviour in that case.
    """
    if not heatmap:
        return []
    try:
        sentiments = [float(d["sentiment"]) for d in heatmap]
    except Exception:
        return []

    zs, median, mad = mad_modified_z(sentiments)
    if not zs:
        return []

    flagged: list[dict] = []
    for d, z in zip(heatmap, zs):
        if abs(z) >= z_thresh:
            out = dict(d)
            out["z"] = round(z, 2)
            out["direction"] = "positive" if z > 0 else "negative"
            out["median"] = round(median, 3)
            out["mad"] = round(mad, 3)
            flagged.append(out)

    flagged.sort(key=lambda d: abs(d["z"]), reverse=True)
    return flagged


def joint_outliers(rows: list[list[float]], z_thresh: float = 3.5) -> list[int]:
    """Multivariate robust outlier detection via per-column-MAD-scaled distance.

    ``rows`` is a list of equal-length numeric feature vectors. Each column is
    centred on its median and scaled by its MAD (robust), then a per-row
    Euclidean distance in that scaled space is computed. Rows whose distance is
    itself a robust outlier (modified z over the distance distribution) are
    returned as indices, sorted by distance descending.

    Deterministic, pure-numpy, no RNG. Returns ``[]`` on any failure or when the
    sample is too small. Optional helper — the single-axis ``segment_outliers``
    covers the common case.
    """
    if not _HAVE_NUMPY or not rows:
        return []
    try:
        m = np.asarray(rows, dtype=float)
    except Exception:
        return []
    if m.ndim != 2 or m.shape[0] < _MIN_SAMPLE:
        return []

    med = np.median(m, axis=0)
    mad = np.median(np.abs(m - med), axis=0)
    # Guard zero-MAD columns so they don't blow up the division.
    mad_safe = np.where(mad > 0.0, mad, 1.0)
    scaled = (m - med) / (mad_safe / _MAD_SCALE)
    dist = np.sqrt(np.sum(scaled ** 2, axis=1))

    zs, _, _ = mad_modified_z([float(x) for x in dist])
    if not zs:
        return []

    idx = [i for i, z in enumerate(zs) if z >= z_thresh]
    idx.sort(key=lambda i: float(dist[i]), reverse=True)
    return idx
