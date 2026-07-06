"""Tests for semantic fault-line dedup (cascade/ml/cluster.py) on synthetic data.

The real embedding backend (Ollama) is absent in CI, so we test both the
graceful-degradation path (identity mapping / zero novelty) and, via a fake
embedder, the actual merge/novelty math.
"""

import cascade.ml.cluster as cluster
from cascade.ml.cluster import merge_fault_lines, novelty_scores


def _fake_embed(vectors_by_text):
    """Build an embed_texts stand-in returning fixed vectors per text."""
    def _embed(texts):
        return [vectors_by_text[t] for t in texts]
    return _embed


def test_merge_identity_when_backend_unavailable(monkeypatch):
    monkeypatch.setattr(cluster, "embed_texts", lambda texts: None)
    titles = ["alpha tension", "beta rift", "alpha friction"]
    assert merge_fault_lines(titles) == {0: 0, 1: 1, 2: 2}


def test_merge_groups_semantically_close_titles(monkeypatch):
    titles = ["benefits cut backlash", "anger over benefits reduction", "logo redesign"]
    monkeypatch.setattr(cluster, "embed_texts", _fake_embed({
        "benefits cut backlash":         [1.0, 0.0, 0.05],
        "anger over benefits reduction": [0.98, 0.02, 0.04],   # ~same direction
        "logo redesign":                 [0.0, 1.0, 0.0],      # orthogonal
    }))
    mapping = merge_fault_lines(titles, sim_threshold=0.9)
    assert mapping[0] == 0
    assert mapping[1] == 0   # merged into the first canonical
    assert mapping[2] == 2   # stays separate


def test_merge_single_title_is_identity():
    assert merge_fault_lines(["only one"]) == {0: 0}


def test_novelty_zero_when_backend_unavailable(monkeypatch):
    monkeypatch.setattr(cluster, "embed_texts", lambda texts: None)
    assert novelty_scores(["a", "b"], ["axis1"]) == [0.0, 0.0]


def test_novelty_high_for_far_from_anchors(monkeypatch):
    monkeypatch.setattr(cluster, "embed_texts", _fake_embed({
        "known axis issue": [1.0, 0.0],
        "totally new rift": [0.0, 1.0],
        "anchor":           [1.0, 0.0],
    }))
    scores = novelty_scores(["known axis issue", "totally new rift"], ["anchor"])
    assert scores[0] < 0.1    # aligned with the anchor → not novel
    assert scores[1] > 0.9    # orthogonal to every anchor → novel


def test_novelty_empty_inputs():
    assert novelty_scores([], ["anchor"]) == []
