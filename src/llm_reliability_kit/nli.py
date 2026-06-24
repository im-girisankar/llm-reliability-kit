"""
nli.py — NLI (Natural Language Inference) backends for faithfulness scoring.

Provides two interchangeable backends that both satisfy the
``support_fn(sentence, context) -> bool`` seam consumed by
``faithfulness_score``:

  - ``LexicalSupport``     — wraps the existing normalized-containment check
                             (zero-dep, always available).
  - ``CrossEncoderNLI``    — wraps ``sentence_transformers.CrossEncoder``
                             (optional; requires ``pip install 'llm-reliability-kit[nli]'``).

Factory
-------
``make_support_fn(backend="lexical"|"nli", **kw) -> Callable[[str, str], bool]``
    Preferred entry-point for choosing a backend at runtime.

Standalone helpers
------------------
``make_nli_support_fn(model=None, threshold=0.5) -> Callable[[str, str], bool]``
    Convenience wrapper around ``CrossEncoderNLI``.

Design
------
- Heavy imports (``sentence_transformers``) are **never** loaded at module level.
  The ``CrossEncoder`` is imported lazily inside ``CrossEncoderNLI.__init__``.
- ``pytest`` with zero optional extras installed must still collect and pass this
  module (all references to sentence-transformers are inside try/except blocks).
"""

from __future__ import annotations

from collections.abc import Callable

from llm_reliability_kit.metrics import normalized_containment

# Default NLI model — small but good enough for most faithfulness checks.
_DEFAULT_NLI_MODEL: str = "cross-encoder/nli-deberta-v3-small"

# NLI label order returned by nli-deberta-v3-small:
# index 0 → contradiction, 1 → entailment, 2 → neutral
# (confirmed by the cross-encoder/nli-deberta-v3-small model card)
_ENTAILMENT_IDX: int = 1

# Default containment threshold (mirrors faithfulness._DEFAULT_THRESHOLD)
_DEFAULT_CONTAINMENT_THRESHOLD: float = 0.25


# ---------------------------------------------------------------------------
# LexicalSupport — wraps normalized_containment
# ---------------------------------------------------------------------------


class LexicalSupport:
    """Lexical containment backend — mirrors the default faithfulness check.

    Parameters
    ----------
    threshold:
        Minimum ``normalized_containment`` score for a sentence to count
        as supported.  Default 0.25.
    """

    def __init__(self, threshold: float = _DEFAULT_CONTAINMENT_THRESHOLD) -> None:
        self.threshold = threshold

    def supports(self, sentence: str, context: str) -> bool:
        """Return True if *sentence* is lexically contained in *context*."""
        return normalized_containment(sentence, context) >= self.threshold


# ---------------------------------------------------------------------------
# CrossEncoderNLI — sentence-transformers backend (optional, lazy)
# ---------------------------------------------------------------------------


class CrossEncoderNLI:
    """NLI backend using a ``sentence_transformers.CrossEncoder`` model.

    The ``sentence_transformers`` package is imported **lazily** inside
    ``__init__``.  If it is not installed, a clear ``ImportError`` is raised
    with installation instructions.

    Parameters
    ----------
    model:
        HuggingFace model name / path.  Defaults to
        ``"cross-encoder/nli-deberta-v3-small"``.
    """

    def __init__(self, model: str | None = None) -> None:
        model_name = model or _DEFAULT_NLI_MODEL
        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "CrossEncoderNLI requires sentence-transformers. "
                "Install it with:  pip install 'llm-reliability-kit[nli]'"
            ) from exc
        self._model = CrossEncoder(model_name)

    def entails(self, premise: str, hypothesis: str) -> float:
        """Return the entailment probability of *hypothesis* given *premise*.

        Parameters
        ----------
        premise:
            The text that serves as evidence (typically the context).
        hypothesis:
            The claim to verify (typically an answer sentence).

        Returns
        -------
        float in [0, 1] — probability that *premise* entails *hypothesis*.
        """
        scores = self._model.predict([(premise, hypothesis)])
        # predict returns shape (1, num_labels); softmax is applied by default.
        return float(scores[0][_ENTAILMENT_IDX])


# ---------------------------------------------------------------------------
# make_nli_support_fn — convenience factory for CrossEncoderNLI
# ---------------------------------------------------------------------------


def make_nli_support_fn(
    model: str | None = None,
    threshold: float = 0.5,
) -> Callable[[str, str], bool]:
    """Return a ``support_fn(sentence, context) -> bool`` backed by an NLI model.

    The returned callable checks whether *context* entails *sentence* with a
    probability >= *threshold*.  It plugs directly into
    ``faithfulness_score(..., support_fn=...)``.

    Parameters
    ----------
    model:
        HuggingFace model name / local path for the CrossEncoder.
        Defaults to ``"cross-encoder/nli-deberta-v3-small"``.
    threshold:
        Minimum entailment probability to count a sentence as supported.
        Default 0.5.

    Returns
    -------
    Callable[[str, str], bool]
        ``support_fn(sentence, context)`` — returns True when the context
        entails the sentence with probability >= threshold.

    Raises
    ------
    ImportError
        If ``sentence_transformers`` is not installed.  Install with
        ``pip install 'llm-reliability-kit[nli]'``.
    """
    nli = CrossEncoderNLI(model=model)

    def support_fn(sentence: str, context: str) -> bool:
        return nli.entails(context, sentence) >= threshold

    return support_fn


# ---------------------------------------------------------------------------
# make_support_fn — unified factory for both backends
# ---------------------------------------------------------------------------


def make_support_fn(
    backend: str = "lexical",
    **kw: object,
) -> Callable[[str, str], bool]:
    """Unified factory for faithfulness support functions.

    Parameters
    ----------
    backend:
        ``"lexical"`` (default) — uses ``LexicalSupport`` (zero-dep).
        ``"nli"``               — uses ``CrossEncoderNLI`` via
                                  ``make_nli_support_fn``.
    **kw:
        Keyword arguments forwarded to the chosen backend constructor.

        For ``"lexical"``: accepts ``threshold`` (float, default 0.25).
        For ``"nli"``:     accepts ``model`` (str | None) and
                           ``threshold`` (float, default 0.5).

    Returns
    -------
    Callable[[str, str], bool]
        ``support_fn(sentence, context) -> bool``.

    Raises
    ------
    ValueError
        If *backend* is not ``"lexical"`` or ``"nli"``.
    ImportError
        If backend is ``"nli"`` and sentence-transformers is not installed.
    """
    if backend == "lexical":
        threshold = float(kw.get("threshold", _DEFAULT_CONTAINMENT_THRESHOLD))  # type: ignore[arg-type]
        ls = LexicalSupport(threshold=threshold)
        return ls.supports
    if backend == "nli":
        model = kw.get("model", None)
        threshold = float(kw.get("threshold", 0.5))  # type: ignore[arg-type]
        return make_nli_support_fn(model=model, threshold=threshold)  # type: ignore[arg-type]
    raise ValueError(f"Unknown backend {backend!r}. Choose 'lexical' or 'nli'.")
