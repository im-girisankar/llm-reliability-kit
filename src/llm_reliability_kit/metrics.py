"""
metrics.py — Deterministic text-metric helpers.

All functions are pure (no I/O, no randomness) and operate on plain strings.
They form the building blocks for consistency and faithfulness scoring.

Ranges
------
- jaccard_similarity  : [0, 1]  — 1 = identical token sets
- hash_cosine         : [0, 1]  — 1 = identical documents (deterministic approx)
- normalized_containment : [0, 1]  — fraction of A's tokens found in B
- split_sentences     : list[str] — sentence segments (non-empty)
"""

from __future__ import annotations

import re
import zlib

import numpy as np


def _stable_hash(s: str) -> int:
    """Process-independent hash (unlike builtin ``hash`` which is PYTHONHASHSEED-salted)."""
    return zlib.crc32(s.encode("utf-8"))

# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric characters, drop empty tokens."""
    return [t for t in re.split(r"\W+", text.lower()) if t]


# ---------------------------------------------------------------------------
# Jaccard similarity
# ---------------------------------------------------------------------------


def jaccard_similarity(a: str, b: str) -> float:
    """Token-set Jaccard similarity between two strings.

    Range: [0, 1].  1 = identical token sets; 0 = no overlap.
    Both strings are lowercased and split on non-alphanumeric characters.

    Edge case: both empty → returns 1.0 (identical empty sets).
    """
    tokens_a = set(_tokenize(a))
    tokens_b = set(_tokenize(b))
    if not tokens_a and not tokens_b:
        return 1.0
    union = tokens_a | tokens_b
    if not union:
        return 0.0
    return len(tokens_a & tokens_b) / len(union)


# ---------------------------------------------------------------------------
# Deterministic hash embedding + cosine
# ---------------------------------------------------------------------------

_EMBED_DIM = 256  # small enough to be fast; large enough for reasonable spread


def _hash_embed(text: str, dim: int = _EMBED_DIM) -> np.ndarray:
    """Map text to a deterministic unit vector via token hashing.

    Each token contributes +1 or -1 to a slot determined by its hash,
    producing a count vector that is then L2-normalised.  This is a
    simplified random-projection / SimHash variant that requires only numpy
    and is fully reproducible across processes (uses a CRC32-based stable hash,
    not Python's PYTHONHASHSEED-salted builtin ``hash``).

    Parameters
    ----------
    text:
        Input string.
    dim:
        Embedding dimension (default 256).

    Returns
    -------
    np.ndarray of shape (dim,), L2-normalised (or zero vector if no tokens).
    """
    vec = np.zeros(dim, dtype=np.float64)
    for token in _tokenize(text):
        slot = _stable_hash(token) % dim
        sign = 1 if (_stable_hash(token + "_sign") % 2 == 0) else -1
        vec[slot] += sign
    norm = np.linalg.norm(vec)
    if norm == 0.0:
        return vec
    return vec / norm


def hash_cosine(a: str, b: str) -> float:
    """Cosine similarity between deterministic hash embeddings of two strings.

    Range: [0, 1] (clipped from the raw [-1, 1] cosine range so that
    anti-correlated documents don't produce negative scores in downstream use).

    Notes
    -----
    - Deterministic across processes/runs (CRC32-based hashing).
    - NOT semantically aware; use sentence-transformers for semantic similarity.
    """
    va = _hash_embed(a)
    vb = _hash_embed(b)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0.0 or norm_b == 0.0:
        # One or both strings produced no tokens
        return 1.0 if (norm_a == 0.0 and norm_b == 0.0) else 0.0
    raw = float(np.dot(va, vb))
    return float(np.clip(raw, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Normalised containment
# ---------------------------------------------------------------------------


def normalized_containment(a: str, b: str) -> float:
    """Fraction of tokens in *a* that also appear in *b*.

    Range: [0, 1].  1 = every token in *a* is found in *b*.

    This is asymmetric: it measures how much of *a* is 'contained' in *b*,
    which is useful for faithfulness checks (does the answer use terms from
    the context?).

    Edge cases
    ----------
    - Empty *a* → 1.0  (vacuously, all zero tokens are contained)
    - Empty *b*, non-empty *a* → 0.0
    """
    tokens_a = set(_tokenize(a))
    tokens_b = set(_tokenize(b))
    if not tokens_a:
        return 1.0
    if not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a)


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

# Simple heuristic: split on sentence-ending punctuation followed by whitespace
# or end-of-string.  Handles common abbreviations imperfectly but keeps the
# implementation zero-dependency.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    """Split *text* into sentences using punctuation heuristics.

    Returns a list of non-empty, stripped sentence strings.
    Single-sentence texts or texts with no terminal punctuation are returned
    as a one-element list.
    """
    parts = _SENTENCE_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]
