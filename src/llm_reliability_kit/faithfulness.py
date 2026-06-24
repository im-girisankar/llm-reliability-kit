"""
faithfulness.py — RAG groundedness / faithfulness scoring.

Given an LLM answer and the retrieved/source context, this module estimates
what fraction of the answer's claims are lexically supported by the context.

Public API
----------
faithfulness_score(answer, context, threshold=0.25, support_fn=None) -> float
    Score in [0, 1].  1 = every sentence in the answer is supported.

Design
------
Default support test: each answer sentence is checked against the context
using ``normalized_containment``.  A sentence is considered *supported* if
its containment score meets or exceeds *threshold*.

This is a lexical proxy — it does NOT do semantic inference.  For genuine
NLI-based faithfulness, pass a *support_fn* that wraps an NLI model.

Pluggable NLI backend (optional, lazy import)
----------------------------------------------
If you pass a *support_fn*, it receives ``(sentence: str, context: str) -> bool``
and should return True if the sentence is entailed by the context.

To use the built-in NLI backend (requires ``pip install 'llm-reliability-kit[nli]'``):

    from llm_reliability_kit.nli import make_nli_support_fn
    support_fn = make_nli_support_fn(threshold=0.5)
    score = faithfulness_score(answer, context, support_fn=support_fn)

Or use the unified factory to select the backend by name:

    from llm_reliability_kit.nli import make_support_fn
    # lexical (default, zero-dep):
    support_fn = make_support_fn("lexical", threshold=0.25)
    # NLI (requires sentence-transformers):
    support_fn = make_support_fn("nli", threshold=0.5)

Heavy dependencies (e.g., ``sentence_transformers``) are never imported at
module level — they are loaded lazily only when explicitly requested.
"""

from __future__ import annotations

from collections.abc import Callable

from llm_reliability_kit.metrics import normalized_containment, split_sentences

# Default containment threshold: a sentence is "supported" if at least 25 %
# of its tokens appear in the context.  Tune this per use-case.
_DEFAULT_THRESHOLD: float = 0.25


def _default_support(sentence: str, context: str, threshold: float) -> bool:
    """Lexical containment check: True if sentence is contained in context."""
    return normalized_containment(sentence, context) >= threshold


def faithfulness_score(
    answer: str,
    context: str,
    threshold: float = _DEFAULT_THRESHOLD,
    support_fn: Callable[[str, str], bool] | None = None,
) -> float:
    """Estimate the fraction of answer sentences supported by the context.

    Parameters
    ----------
    answer:
        The LLM-generated answer to evaluate.
    context:
        The retrieved / reference text that the answer should be grounded in.
    threshold:
        Minimum ``normalized_containment`` for a sentence to count as
        supported (only used when *support_fn* is None).  Default 0.25.
    support_fn:
        Optional callable ``f(sentence, context) -> bool``.  When provided,
        used instead of the default lexical containment check.  Enables
        plugging in an NLI model without touching this module.

    Returns
    -------
    float in [0, 1].
        1.0 — every sentence in the answer is supported by the context.
        0.0 — no sentence in the answer is supported.

    Edge cases
    ----------
    - Empty answer → 1.0  (no sentences to be unsupported)
    - Empty context → 0.0  (nothing can be supported by empty context)
    - Single-word answer that splits into one sentence → standard check.
    """
    sentences = split_sentences(answer)
    if not sentences:
        return 1.0
    if not context or not context.strip():
        return 0.0

    if support_fn is not None:

        def checker(s: str) -> bool:
            return support_fn(s, context)

    else:

        def checker(s: str) -> bool:  # type: ignore[misc]
            return _default_support(s, context, threshold)

    supported = sum(1 for s in sentences if checker(s))
    return supported / len(sentences)
