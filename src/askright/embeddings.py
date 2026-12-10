"""Sentence embeddings for near-duplicate checks. At a few hundred questions a full numpy
cosine comparison takes milliseconds, so there is no vector database.

Uses sentence-transformers (all-MiniLM-L6-v2) when installed (`pip install .[embeddings]`).
Without it, falls back to hashed character n-grams so tests and CI run without torch;
the fallback only catches near-verbatim copies, so run the real model before a release.
"""

from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
_DIM = 2048


@lru_cache(maxsize=1)
def _model():
    if os.environ.get("AR_EMBEDDINGS") == "fallback":
        return None
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    return SentenceTransformer(MODEL_NAME)


def backend() -> str:
    return "minilm" if _model() is not None else "char-ngram-fallback"


def _hashed_ngrams(text: str) -> np.ndarray:
    v = np.zeros(_DIM)
    t = re.sub(r"\s+", " ", text.lower())
    for n in (3, 4, 5):
        for i in range(len(t) - n + 1):
            h = int(hashlib.md5(t[i : i + n].encode()).hexdigest()[:8], 16)
            v[h % _DIM] += 1
    return v


def embed(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, _DIM))
    m = _model()
    vecs = m.encode(texts, convert_to_numpy=True) if m is not None else np.stack([_hashed_ngrams(t) for t in texts])
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1, norms)


def max_similarity(new: list[str], against: list[str]) -> list[tuple[float, int]]:
    """For each new text, (highest cosine vs `against`, index of that match); (0, -1) if empty."""
    if not against:
        return [(0.0, -1)] * len(new)
    sims = embed(new) @ embed(against).T
    return [(float(row.max()), int(row.argmax())) for row in sims]
