"""Tests for robust distribution-aware outlier stats (cascade/ml/stats.py).
No LLM, no ground truth.
"""

from cascade.ml.stats import mad_modified_z, segment_outliers, joint_outliers


def _heatmap(values):
    return [{"name": f"S{i}", "sentiment": v} for i, v in enumerate(values)]


def test_mad_modified_z_small_sample_empty():
    zs, med, mad = mad_modified_z([0.1, 0.2])
    assert zs == []


def test_segment_outliers_flags_relative_outlier_below_fixed_threshold():
    # Tight cluster near 0.0 plus one segment at -0.5. The divergence (0.5) is
    # below a legacy fixed 0.55 cut, but it is a clear statistical outlier.
    vals = [0.0, 0.02, -0.01, 0.01, 0.0, -0.02, 0.0, -0.5]
    flagged = segment_outliers(_heatmap(vals))
    assert any(d["name"] == "S7" for d in flagged)
    s7 = next(d for d in flagged if d["name"] == "S7")
    assert s7["direction"] == "negative"


def test_segment_outliers_ignores_uniform_spread():
    # Uniformly polarised ±0.6 — wide but no single outlier. A fixed 0.55 cut
    # would spuriously flag every segment; the robust method flags nothing.
    vals = [0.6, -0.6, 0.6, -0.6, 0.6, -0.6, 0.6, -0.6]
    flagged = segment_outliers(_heatmap(vals))
    assert flagged == []


def test_segment_outliers_empty_and_safe():
    assert segment_outliers([]) == []


def test_joint_outliers_detects_multivariate_outlier():
    # Inliers form a loose cloud near (0.1, 0.2, 0.0); the last row is jointly far.
    rows = [
        [0.10, 0.20, 0.00], [0.12, 0.18, 0.02], [0.08, 0.22, -0.01],
        [0.11, 0.19, 0.01], [0.09, 0.21, 0.00], [0.13, 0.17, -0.02],
        [0.10, 0.20, 0.01], [0.07, 0.23, 0.00],
        [0.90, 0.95, 0.80],
    ]
    idx = joint_outliers(rows)
    assert 8 in idx
