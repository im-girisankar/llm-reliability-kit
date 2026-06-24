"""
tests/test_nli.py — Unit tests for llm_reliability_kit.nli.

All tests are offline: no model is downloaded.  Mock/stub objects replace the
real CrossEncoder so pytest passes with zero optional extras installed.

Test structure
--------------
TestLexicalSupport
    Tests for the LexicalSupport wrapper (zero-dep, always available).

TestMakeNliSupportFnMocked
    Tests for make_nli_support_fn using a fake entailer (no sentence-transformers).

TestMakeSupportFnFactory
    Tests for the make_support_fn unified factory with both backends.

TestFaithfulnessScoreWithNliMocked
    Integration tests: faithfulness_score uses a mocked NLI support_fn.

TestCrossEncoderNLIImportError
    Verify that a clear ImportError is raised when sentence-transformers is absent.

TestCrossEncoderNLIRealModel  (guarded by pytest.importorskip)
    Smoke test with the real CrossEncoderNLI — skipped when sentence-transformers
    is not installed.
"""

from __future__ import annotations

import pytest

from llm_reliability_kit.faithfulness import faithfulness_score
from llm_reliability_kit.nli import (
    CrossEncoderNLI,
    LexicalSupport,
    make_nli_support_fn,
    make_support_fn,
)

# ---------------------------------------------------------------------------
# Helpers / stubs
# ---------------------------------------------------------------------------


class _FakeNLIModel:
    """Stub that mimics sentence_transformers.CrossEncoder.predict().

    predict(pairs) returns shape (n, 3) where columns are
    [contradiction_prob, entailment_prob, neutral_prob].

    Parameters
    ----------
    entailment_prob:
        Fixed entailment probability to return for every pair.
    """

    def __init__(self, entailment_prob: float) -> None:
        self._ep = entailment_prob

    def predict(self, pairs: list) -> list:
        """Return a fixed entailment probability for each pair."""
        # column 1 = entailment; columns 0 and 2 split the remaining probability
        half_rest = (1.0 - self._ep) / 2.0
        return [[half_rest, self._ep, half_rest]] * len(pairs)


def _make_fake_nli(entailment_prob: float) -> CrossEncoderNLI:
    """Construct a CrossEncoderNLI whose internal model is replaced by a stub."""
    obj = object.__new__(CrossEncoderNLI)
    obj._model = _FakeNLIModel(entailment_prob)  # type: ignore[attr-defined]
    return obj


# ---------------------------------------------------------------------------
# TestLexicalSupport
# ---------------------------------------------------------------------------


class TestLexicalSupport:
    def test_contained_sentence_is_supported(self) -> None:
        """Sentence whose tokens are all in the context passes at default threshold.

        'paris france' both appear in the context → containment = 1.0 ≥ 0.25.
        """
        ls = LexicalSupport(threshold=0.25)
        assert ls.supports("Paris France", "Paris is the capital of France.") is True

    def test_unrelated_sentence_is_not_supported(self) -> None:
        """Sentence with no token overlap with the context fails.

        'unicorns mythical' share no tokens with 'paris capital france'.
        """
        ls = LexicalSupport(threshold=0.25)
        assert ls.supports("Unicorns are mythical.", "Paris is the capital of France.") is False

    def test_threshold_respected(self) -> None:
        """A very high threshold should flip a borderline sentence to unsupported."""
        ls_strict = LexicalSupport(threshold=0.99)
        # 'the dog ran' → containment against 'the dog ran fast' is 3/3 = 1.0
        assert ls_strict.supports("the dog ran", "the dog ran fast") is True
        # 'the dog slept' → containment 2/3 ≈ 0.67 — still passes at 0.99? No.
        assert ls_strict.supports("the dog slept soundly", "the dog ran fast") is False

    def test_custom_threshold(self) -> None:
        """LexicalSupport threshold is configurable.

        At threshold=0.0, normalized_containment(s, ctx) >= 0.0 is always True,
        so every sentence is considered supported regardless of overlap.
        """
        ls = LexicalSupport(threshold=0.0)
        # no token overlap → containment = 0.0; 0.0 >= 0.0 → True
        assert ls.supports("xyz", "abc") is True
        # overlap present → also True
        assert ls.supports("abc", "abc def") is True


# ---------------------------------------------------------------------------
# TestMakeNliSupportFnMocked
# ---------------------------------------------------------------------------


class TestMakeNliSupportFnMocked:
    def test_high_entailment_marks_sentence_supported(self) -> None:
        """When the mock entailer says 0.9, sentence is supported at threshold 0.5.

        make_nli_support_fn calls nli.entails(context, sentence) >= threshold.
        """
        fake_nli = _make_fake_nli(entailment_prob=0.9)
        # Manually wire support_fn to use our stub
        threshold = 0.5

        def support_fn(sentence: str, context: str) -> bool:
            return fake_nli.entails(context, sentence) >= threshold

        result = support_fn("Paris is the capital of France.", "Paris is in France.")
        assert result is True

    def test_low_entailment_marks_sentence_unsupported(self) -> None:
        """When the mock entailer says 0.1, sentence is unsupported at threshold 0.5."""
        fake_nli = _make_fake_nli(entailment_prob=0.1)
        threshold = 0.5

        def support_fn(sentence: str, context: str) -> bool:
            return fake_nli.entails(context, sentence) >= threshold

        result = support_fn("Quantum entanglement is instant.", "Paris is in France.")
        assert result is False

    def test_boundary_at_threshold(self) -> None:
        """Entailment exactly equal to threshold is treated as supported (>=)."""
        fake_nli = _make_fake_nli(entailment_prob=0.5)
        threshold = 0.5

        def support_fn(sentence: str, context: str) -> bool:
            return fake_nli.entails(context, sentence) >= threshold

        assert support_fn("Any sentence.", "Any context.") is True

    def test_just_below_threshold_is_unsupported(self) -> None:
        """Entailment just below threshold is unsupported."""
        fake_nli = _make_fake_nli(entailment_prob=0.499)
        threshold = 0.5

        def support_fn(sentence: str, context: str) -> bool:
            return fake_nli.entails(context, sentence) >= threshold

        assert support_fn("Any sentence.", "Any context.") is False

    def test_make_nli_support_fn_via_monkeypatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """make_nli_support_fn returns a working support_fn when CrossEncoderNLI is mocked.

        We monkeypatch CrossEncoderNLI.__init__ to inject a fake model, avoiding
        any real model download or sentence_transformers import.
        """

        def _fake_init(self: CrossEncoderNLI, model: str | None = None) -> None:
            self._model = _FakeNLIModel(entailment_prob=0.8)

        monkeypatch.setattr(CrossEncoderNLI, "__init__", _fake_init)

        support_fn = make_nli_support_fn(threshold=0.5)
        assert support_fn("Paris is the capital.", "Paris is in France.") is True

    def test_make_nli_support_fn_low_entailment_via_monkeypatch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """make_nli_support_fn marks a contradicted sentence as unsupported."""

        def _fake_init(self: CrossEncoderNLI, model: str | None = None) -> None:
            self._model = _FakeNLIModel(entailment_prob=0.1)

        monkeypatch.setattr(CrossEncoderNLI, "__init__", _fake_init)

        support_fn = make_nli_support_fn(threshold=0.5)
        assert support_fn("Quantum foam is delicious.", "Paris is in France.") is False


# ---------------------------------------------------------------------------
# TestMakeSupportFnFactory
# ---------------------------------------------------------------------------


class TestMakeSupportFnFactory:
    def test_lexical_backend_returns_callable(self) -> None:
        """make_support_fn('lexical') returns a callable."""
        fn = make_support_fn("lexical")
        assert callable(fn)

    def test_lexical_backend_supports_contained_sentence(self) -> None:
        """Lexical backend correctly identifies a contained sentence."""
        fn = make_support_fn("lexical", threshold=0.25)
        assert fn("Paris France", "Paris is the capital of France.") is True

    def test_lexical_backend_rejects_unrelated_sentence(self) -> None:
        """Lexical backend correctly rejects an unrelated sentence."""
        fn = make_support_fn("lexical", threshold=0.25)
        assert fn("Unicorns are mythical.", "Paris is the capital of France.") is False

    def test_nli_backend_via_monkeypatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """make_support_fn('nli') wires up CrossEncoderNLI (mocked)."""

        def _fake_init(self: CrossEncoderNLI, model: str | None = None) -> None:
            self._model = _FakeNLIModel(entailment_prob=0.9)

        monkeypatch.setattr(CrossEncoderNLI, "__init__", _fake_init)

        fn = make_support_fn("nli", threshold=0.5)
        assert callable(fn)
        assert fn("Paris is the capital.", "Paris is in France.") is True

    def test_invalid_backend_raises_value_error(self) -> None:
        """Unknown backend name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown backend"):
            make_support_fn("unknown_backend")


# ---------------------------------------------------------------------------
# TestFaithfulnessScoreWithNliMocked
# ---------------------------------------------------------------------------


class TestFaithfulnessScoreWithNliMocked:
    def test_all_sentences_entailed_score_is_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When mock NLI entails every sentence, faithfulness_score → 1.0.

        Expected: 2 sentences, both entailed → 2/2 = 1.0.
        """

        def _fake_init(self: CrossEncoderNLI, model: str | None = None) -> None:
            self._model = _FakeNLIModel(entailment_prob=0.95)

        monkeypatch.setattr(CrossEncoderNLI, "__init__", _fake_init)

        support_fn = make_nli_support_fn(threshold=0.5)
        answer = "Paris is the capital of France. The Eiffel Tower is in Paris."
        context = "Paris is the capital of France and has the Eiffel Tower."
        score = faithfulness_score(answer, context, support_fn=support_fn)
        assert score == pytest.approx(1.0)

    def test_no_sentences_entailed_score_is_zero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """When mock NLI entails nothing, faithfulness_score → 0.0.

        Expected: 2 sentences, neither entailed → 0/2 = 0.0.
        """

        def _fake_init(self: CrossEncoderNLI, model: str | None = None) -> None:
            self._model = _FakeNLIModel(entailment_prob=0.05)

        monkeypatch.setattr(CrossEncoderNLI, "__init__", _fake_init)

        support_fn = make_nli_support_fn(threshold=0.5)
        answer = "Quantum foam is delicious. Unicorns are real."
        context = "Paris is the capital of France and has the Eiffel Tower."
        score = faithfulness_score(answer, context, support_fn=support_fn)
        assert score == pytest.approx(0.0)

    def test_partial_entailment_score_is_half(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One entailed, one not → score 0.5.

        Expected: first call returns 0.9, second 0.1 — alternating via a counter.
        """
        call_count = {"n": 0}

        class _AlternatingFakeModel:
            def predict(self, pairs: list) -> list:
                call_count["n"] += 1
                ep = 0.9 if call_count["n"] % 2 == 1 else 0.1
                half_rest = (1.0 - ep) / 2.0
                return [[half_rest, ep, half_rest]]

        def _fake_init(self: CrossEncoderNLI, model: str | None = None) -> None:
            self._model = _AlternatingFakeModel()

        monkeypatch.setattr(CrossEncoderNLI, "__init__", _fake_init)

        support_fn = make_nli_support_fn(threshold=0.5)
        # Two-sentence answer; first sentence entailed, second not
        answer = "Paris is the capital of France. Unicorns are mythical creatures."
        context = "Paris is the capital of France."
        score = faithfulness_score(answer, context, support_fn=support_fn)
        assert score == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# TestCrossEncoderNLIImportError
# ---------------------------------------------------------------------------


class TestCrossEncoderNLIImportError:
    def test_import_error_when_sentence_transformers_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """CrossEncoderNLI raises a clear ImportError if sentence-transformers is absent.

        We simulate the absence by making the import fail inside __init__.
        """
        import builtins

        real_import = builtins.__import__

        def _mock_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "sentence_transformers":
                raise ImportError("No module named 'sentence_transformers'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _mock_import)

        with pytest.raises(ImportError, match="pip install 'llm-reliability-kit\\[nli\\]'"):
            CrossEncoderNLI()


# ---------------------------------------------------------------------------
# TestCrossEncoderNLIRealModel — skipped when sentence-transformers not installed
# ---------------------------------------------------------------------------


class TestCrossEncoderNLIRealModel:
    @pytest.fixture(autouse=True)
    def _require_sentence_transformers(self) -> None:
        pytest.importorskip("sentence_transformers")

    def test_real_model_entails_returns_float_in_range(self) -> None:
        """CrossEncoderNLI.entails returns a float in [0, 1] for a basic pair.

        This test is skipped unless sentence-transformers is installed.
        The model may be downloaded on first run.
        """
        nli = CrossEncoderNLI()
        score = nli.entails(
            premise="Paris is the capital of France.",
            hypothesis="Paris is in France.",
        )
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    def test_real_make_nli_support_fn_produces_callable(self) -> None:
        """make_nli_support_fn returns a working support_fn with the real model.

        Skipped unless sentence-transformers is installed.
        """
        support_fn = make_nli_support_fn(threshold=0.5)
        # The real model should agree that a premise entails itself
        result = support_fn("Paris is the capital of France.", "Paris is the capital of France.")
        assert isinstance(result, bool)
