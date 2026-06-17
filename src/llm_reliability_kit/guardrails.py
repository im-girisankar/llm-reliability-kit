"""
guardrails.py — Threshold-based guardrail using the Hallucination Risk Index.

Simple, composable: compute HRI and flag responses that exceed a threshold.

Public API
----------
flag(answer, context=None, samples=None, threshold=0.5) -> bool
    True if HRI >= threshold (i.e., the response should be flagged).
"""

from __future__ import annotations

from llm_reliability_kit.hallucination import hri as _hri

_DEFAULT_THRESHOLD: float = 0.5


def flag(
    answer: str,
    context: str | None = None,
    samples: list[str] | None = None,
    threshold: float = _DEFAULT_THRESHOLD,
) -> bool:
    """Flag an LLM answer as potentially hallucinated.

    Parameters
    ----------
    answer:
        The LLM-generated answer to check.
    context:
        Optional retrieved / reference text for faithfulness scoring.
    samples:
        Optional list of sampled answers for self-consistency scoring.
    threshold:
        HRI value above which the answer is flagged.  Default 0.5.
        Calibrate per domain: lower for high-stakes applications (e.g. 0.3),
        higher for more permissive filtering (e.g. 0.7).

    Returns
    -------
    bool
        True  — the answer's HRI meets or exceeds *threshold*; flag it.
        False — the answer's HRI is below *threshold*; pass it through.

    Notes
    -----
    When neither *context* nor *samples* are provided, HRI returns 0.5 and
    the behaviour depends on *threshold*:
    - threshold <= 0.5 → always flagged (maximally conservative)
    - threshold > 0.5  → never flagged (maximally permissive)
    Set at least one of *context* or *samples* for a meaningful result.
    """
    score = _hri(answer, context=context, samples=samples)
    return score >= threshold
