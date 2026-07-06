"""
Semantic fault-line dedup & novelty scoring (unsupervised, no labels).

Today fault lines dedup by EXACT string match, so "benefits cut backlash"
and "anger over the benefits reduction" survive as two separate fault lines. This
module groups semantically-equivalent titles via embedding cosine similarity, and
scores how NOVEL each fault line is relative to the known sensitivity-tag axes.

Pure-numpy over already-computed embedding vectors — deterministic for a fixed
embedding model and input order. Exception-safe: ``merge_fault_lines`` degrades to
the identity mapping (no merges) and ``novelty_scores`` to all-zeros on failure,
so the caller falls back to current behaviour.
"""

from __future__ import annotations

try:
    import numpy as np
    _HAVE_NUMPY = True
except Exception:  # pragma: no cover
    _HAVE_NUMPY = False

from .embeddings import embed_texts


def _cosine_matrix(vectors: list[list[float]]):
    """Return the pairwise cosine-similarity matrix for ``vectors`` (numpy)."""
    m = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    unit = m / norms
    return unit @ unit.T


def merge_fault_lines(fault_titles: list[str], sim_threshold: float = 0.82) -> dict[int, int]:
    """Greedy single-link merge of semantically-equivalent fault-line titles.

    Returns a mapping ``{index -> canonical_index}``. Each title is assigned to an
    existing canonical title if its cosine similarity meets ``sim_threshold``,
    otherwise it becomes a new canonical. Deterministic: titles are processed in
    input order, so the first occurrence of a cluster is its canonical.

    Degrades to the identity mapping (every index maps to itself — i.e. no merges)
    when embeddings are unavailable or numpy is missing, preserving today's
    exact-string behaviour at the call site.
    """
    n = len(fault_titles)
    identity = {i: i for i in range(n)}
    if n <= 1 or not _HAVE_NUMPY:
        return identity

    vectors = embed_texts(fault_titles)
    if vectors is None or len(vectors) != n:
        return identity

    try:
        sim = _cosine_matrix(vectors)
    except Exception:
        return identity

    mapping: dict[int, int] = {}
    canonicals: list[int] = []
    for i in range(n):
        assigned = None
        best = sim_threshold
        for c in canonicals:
            s = float(sim[i, c])
            if s >= best:
                best = s
                assigned = c
        if assigned is None:
            canonicals.append(i)
            mapping[i] = i
        else:
            mapping[i] = assigned
    return mapping


def novelty_scores(fault_titles: list[str], axis_anchors: list[str]) -> list[float]:
    """Score how novel each fault line is vs known axes (1 - max cosine to anchors).

    A high score means the fault line is semantically far from every known
    sensitivity-tag axis — a candidate NOVEL cleavage the seed data did not
    anticipate. Returns all-zeros (nothing novel) when embeddings are unavailable.
    """
    n = len(fault_titles)
    if n == 0:
        return []
    if not _HAVE_NUMPY or not axis_anchors:
        return [0.0] * n

    combined = embed_texts(list(fault_titles) + list(axis_anchors))
    if combined is None or len(combined) != n + len(axis_anchors):
        return [0.0] * n

    try:
        m = np.asarray(combined, dtype=float)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        unit = m / norms
        fault_u = unit[:n]
        anchor_u = unit[n:]
        sims = fault_u @ anchor_u.T  # (n_faults, n_anchors)
        max_sim = np.max(sims, axis=1)
        return [round(float(1.0 - s), 3) for s in max_sim]
    except Exception:
        return [0.0] * n
