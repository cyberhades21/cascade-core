"""
Optional text embeddings via the local Ollama client (graceful no-op).

Used for semantic fault-line dedup / novelty. Deliberately reuses the ``ollama``
dependency the project already ships rather than pulling in sentence-transformers
(torch/transformers) — this preserves the "local Ollama, no GPU" property and
adds no heavy download.

``embed_texts`` returns ``None`` on ANY failure (ollama not installed, server
unreachable, model missing, bad response) so callers fall straight back to their
prior non-embedding behaviour. Embeddings are computed at most once per report
and cached per-process by text hash.
"""

from __future__ import annotations

import os

# Per-process cache: text -> embedding vector (list[float]).
_CACHE: dict[str, list[float]] = {}

# Set to False after a probe fails so we don't retry a dead backend per-call.
_BACKEND_OK: bool | None = None


def _model() -> str:
    return os.getenv("CASCADE_EMBED_MODEL", "nomic-embed-text").strip() or "nomic-embed-text"


def _embed_one(client, text: str) -> list[float] | None:
    try:
        resp = client.embeddings(model=_model(), prompt=text)
    except Exception:
        return None
    # ollama returns {"embedding": [...]} (or an object exposing .embedding)
    vec = None
    if isinstance(resp, dict):
        vec = resp.get("embedding")
    else:
        vec = getattr(resp, "embedding", None)
    if not vec:
        return None
    try:
        return [float(x) for x in vec]
    except Exception:
        return None


def embed_texts(texts: list[str]) -> list[list[float]] | None:
    """Embed ``texts`` via Ollama. Returns a list of vectors aligned to ``texts``,
    or ``None`` if the backend is unavailable / any embedding fails.

    Caches by exact text. A single failed embedding aborts the whole batch
    (returns ``None``) so the caller falls back uniformly rather than clustering
    on a partially-embedded set.
    """
    global _BACKEND_OK
    if not texts:
        return []
    if _BACKEND_OK is False:
        return None

    try:
        import ollama
    except Exception:
        _BACKEND_OK = False
        return None

    host = os.getenv("OLLAMA_BASE_URL", "").strip()
    try:
        client = ollama.Client(host=host) if host else ollama.Client()
    except Exception:
        _BACKEND_OK = False
        return None

    out: list[list[float]] = []
    for t in texts:
        if t in _CACHE:
            out.append(_CACHE[t])
            continue
        vec = _embed_one(client, t)
        if vec is None:
            _BACKEND_OK = False
            return None
        _CACHE[t] = vec
        out.append(vec)

    _BACKEND_OK = True
    return out
