"""Tests for the label-free self-consistency outlier check (cascade/ml/consistency.py).
No LLM calls, no ground truth — pure statistical behaviour on synthetic samples.
"""

from cascade.ml.consistency import modified_zscore, flag_reaction, OUTLIER_Z


def test_modified_zscore_flags_extreme():
    # A realistic tight-but-not-degenerate history (small natural spread).
    sample = [0.08, 0.10, 0.12, 0.09, 0.11, 0.10, 0.13, 0.07, 0.10]
    # An extreme value against this cluster should be a clear outlier.
    z = modified_zscore(0.9, sample)
    assert abs(z) >= OUTLIER_Z


def test_modified_zscore_typical_value_is_low():
    sample = [0.1, 0.12, 0.08, 0.11, 0.09, 0.1, 0.13, 0.07]
    z = modified_zscore(0.1, sample)
    assert abs(z) < OUTLIER_Z


def test_modified_zscore_small_sample_returns_zero():
    assert modified_zscore(0.9, [0.1, 0.2]) == 0.0


def test_modified_zscore_degenerate_sample_returns_zero():
    # All identical → no scale to measure against.
    assert modified_zscore(0.9, [0.1, 0.1, 0.1, 0.1]) == 0.0


# Realistic per-agent history: sentiment nudges around +0.1, intensity around 0.2,
# each with small natural spread (the real memory data is never perfectly flat).
_OWN = [
    {"sentiment_delta": d, "intensity": i}
    for d, i in zip(
        [0.08, 0.10, 0.12, 0.09, 0.11, 0.10, 0.13, 0.07],
        [0.18, 0.20, 0.22, 0.19, 0.21, 0.20, 0.23, 0.17],
    )
]


def test_flag_reaction_outlier_low_consistency():
    reaction = {"sentiment_delta": 0.95, "intensity": 0.2}
    flags = flag_reaction(reaction, _OWN, [])
    assert flags["is_outlier"] is True
    assert flags["consistency"] < 0.5
    assert flags["basis"] == "own"


def test_flag_reaction_typical_high_consistency():
    reaction = {"sentiment_delta": 0.10, "intensity": 0.20}
    flags = flag_reaction(reaction, _OWN, [])
    assert flags["is_outlier"] is False
    assert flags["consistency"] > 0.8


def test_flag_reaction_intensity_outlier():
    reaction = {"sentiment_delta": 0.10, "intensity": 0.95}
    flags = flag_reaction(reaction, _OWN, [])
    assert flags["is_outlier"] is True


def test_flag_reaction_falls_back_to_cohort():
    # No own history; cohort provides the reference distribution.
    cohort = [
        {"sentiment_delta": d, "intensity": 0.3}
        for d in [-0.02, 0.0, 0.02, -0.01, 0.01, 0.0]
    ]
    reaction = {"sentiment_delta": 0.99, "intensity": 0.3}
    flags = flag_reaction(reaction, [], cohort)
    assert flags["basis"] == "cohort"
    assert flags["is_outlier"] is True


def test_flag_reaction_no_data_is_neutral():
    flags = flag_reaction({"sentiment_delta": 0.9, "intensity": 0.9}, [], [])
    assert flags["is_outlier"] is False
    assert flags["consistency"] == 1.0
    assert flags["basis"] == "none"


def test_flag_reaction_is_deterministic():
    reaction = {"sentiment_delta": 0.95, "intensity": 0.2}
    a = flag_reaction(reaction, _OWN, [])
    b = flag_reaction(reaction, _OWN, [])
    assert a == b


def test_flag_reaction_never_raises_on_bad_input():
    flags = flag_reaction({"sentiment_delta": "oops"}, [{"sentiment_delta": None}], [])
    assert "consistency" in flags
