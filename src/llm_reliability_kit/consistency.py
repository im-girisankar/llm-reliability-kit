"""
consistency.py — Self-consistency / SelfCheckGPT-style scoring.

Given multiple sampled answers to the same prompt, this module estimates
how much the samples agree with each other.  High agreement → low
hallucination risk; high disagreement → high hallucination risk.

This is the black-box counterpart to white-box activation-based consistency
detection described in the thesis:
    github.com/im-girisankar/hallucination-detection-probing

Public API
----------
consistency_score(samples, similarity_fn=None) -> float
    Score in [0, 1].  1 = perfect agreement across all samples.

hallucination_risk(samples, similarity_fn=None) -> float
    1 - consistency_score.  1 = high hallucination risk.

Pluggable similarity
--------------------
Pass any callable ``f(a: str, b: str) -> float`` as *similarity_fn*.
Default is ``jaccard_similarity`` (token-set Jaccard), which is deterministic
and requires only the standard library + numpy.  Swap in ``hash_cosine``
or a sentence-transformer wrapper for richer comparisons.
"""

from __future__ import annotations

from collections.abc import Callable

from llm_reliability_kit.metrics import jaccard_similarity


def consistency_score(
    samples: list[str],
    similarity_fn: Callable[[str, str], float] | None = None,
) -> float:
    """Measure self-consistency across a list of sampled LLM responses.

    Computes the mean pairwise similarity over all distinct pairs of samples.

    Parameters
    ----------
    samples:
        List of strings — each is one sampled answer to the same prompt.
        Needs at least 2 samples for a meaningful score.
    similarity_fn:
        A callable ``f(a, b) -> float`` in [0, 1].  Defaults to
        ``jaccard_similarity`` (token-set Jaccard, deterministic, zero-dep).

    Returns
    -------
    float in [0, 1].
        1.0 — all samples are identical (maximum consistency).
        0.0 — no lexical overlap between any pair.

    Edge cases
    ----------
    - 0 samples  → returns 1.0  (vacuously consistent)
    - 1 sample   → returns 1.0  (no pairs to disagree)
    - Empty strings are treated as any other string.
    """
    if len(samples) <= 1:
        return 1.0

    sim_fn = similarity_fn if similarity_fn is not None else jaccard_similarity

    total = 0.0
    count = 0
    n = len(samples)
    for i in range(n):
        for j in range(i + 1, n):
            total += sim_fn(samples[i], samples[j])
            count += 1

    return total / count if count > 0 else 1.0


def hallucination_risk(
    samples: list[str],
    similarity_fn: Callable[[str, str], float] | None = None,
) -> float:
    """Convert self-consistency to a hallucination risk score.

    Risk = 1 - consistency_score.

    Range: [0, 1].  1 = high hallucination risk (samples disagree strongly).
    """
    return 1.0 - consistency_score(samples, similarity_fn)
