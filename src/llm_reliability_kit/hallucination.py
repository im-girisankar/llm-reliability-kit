"""
hallucination.py — Hallucination Risk Index (HRI).

The HRI is a black-box composite score in [0, 1] that combines:
  - consistency risk  (derived from self-consistency across multiple samples)
  - unfaithfulness    (1 - faithfulness_score, measuring grounding in context)

This is the *deployable, black-box* counterpart to the white-box
activation-probing approach described in the M.Tech thesis:

    github.com/im-girisankar/hallucination-detection-probing

That thesis probes internal model activations to detect hallucination at
inference time.  HRI achieves similar goals with only text inputs and outputs,
making it model-agnostic and production-ready without model internals access.

Locked design decisions
-----------------------
Weights (subject to empirical tuning per domain):
  w_consistency = 0.5  — weight on consistency-based risk
  w_faithfulness = 0.5  — weight on (1 - faithfulness)

When context is absent, only the consistency component is used (weight 1.0).
When samples are absent, only the faithfulness component is used (weight 1.0).
When both are absent, HRI returns 0.5 (maximally uncertain / uninformative).

Extension point
---------------
``ActivationProbe`` is a Protocol describing the interface for a white-box
hallucination detector.  No implementation is provided here; this serves as
a documented extension point for future integration of the thesis code.

Public API
----------
hri(answer, context=None, samples=None) -> float
    Hallucination Risk Index in [0, 1].
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from llm_reliability_kit.consistency import hallucination_risk as _consistency_risk
from llm_reliability_kit.faithfulness import faithfulness_score as _faithfulness_score

# ---------------------------------------------------------------------------
# Locked weights (documented; change intentionally and update tests)
# ---------------------------------------------------------------------------
_W_CONSISTENCY: float = 0.5
_W_FAITHFULNESS: float = 0.5


# ---------------------------------------------------------------------------
# Extension point: white-box activation probe Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ActivationProbe(Protocol):
    """Protocol for white-box hallucination detectors using model activations.

    This is an extension point — it documents the interface that a future
    integration of the activation-probing thesis code would implement.  No
    concrete implementation is provided in this black-box library.

    Reference
    ---------
    github.com/im-girisankar/hallucination-detection-probing
    """

    def probe(self, prompt: str, response: str) -> float:
        """Return a hallucination risk score in [0, 1] using model internals.

        Parameters
        ----------
        prompt:
            The original user prompt / question.
        response:
            The model-generated response to evaluate.

        Returns
        -------
        float in [0, 1].  Higher = higher hallucination risk.
        """
        ...


# ---------------------------------------------------------------------------
# HRI composite scorer
# ---------------------------------------------------------------------------


def hri(
    answer: str,
    context: str | None = None,
    samples: list[str] | None = None,
) -> float:
    """Compute the Hallucination Risk Index (HRI) for an LLM answer.

    HRI is a composite score in [0, 1] combining:
      - **Consistency risk**  (``w=0.5``): derived from the spread across
        multiple sampled answers to the same prompt.  High spread → high risk.
      - **Unfaithfulness**    (``w=0.5``): ``1 - faithfulness_score``.  Low
        grounding in the provided context → high risk.

    Parameters
    ----------
    answer:
        The primary LLM answer to evaluate.
    context:
        Retrieved / reference text.  If None, the faithfulness component is
        skipped and the consistency component carries full weight.
    samples:
        List of sampled answers (including *answer* itself, or not — both are
        fine).  If None or fewer than 2 samples, the consistency component is
        skipped and the faithfulness component carries full weight.

    Returns
    -------
    float in [0, 1].
        0.0 — no hallucination risk detected.
        1.0 — maximum hallucination risk.
        0.5 — returned when neither context nor samples are provided
               (maximally uncertain / uninformative).

    Caveats
    -------
    - Lexical defaults: the default similarity and support functions are
      token-based, not semantic.  Real deployments should use embeddings
      or an NLI model via the pluggable backends in ``consistency`` and
      ``faithfulness``.
    - Calibration: the 0.5/0.5 weight split is a reasonable prior; it should
      be empirically re-calibrated on domain-specific annotated data.
    """
    has_context = context is not None and context.strip()
    has_samples = samples is not None and len(samples) >= 2

    if not has_context and not has_samples:
        return 0.5  # maximally uncertain

    if has_context and has_samples:
        c_risk = _consistency_risk(samples)  # type: ignore[arg-type]
        f_risk = 1.0 - _faithfulness_score(answer, context)  # type: ignore[arg-type]
        return _W_CONSISTENCY * c_risk + _W_FAITHFULNESS * f_risk

    if has_samples:
        return _consistency_risk(samples)  # type: ignore[arg-type]

    # has_context only
    return 1.0 - _faithfulness_score(answer, context)  # type: ignore[arg-type]
