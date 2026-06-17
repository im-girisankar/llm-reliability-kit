"""
tests/test_faithfulness.py — Unit tests for faithfulness / groundedness scoring.

Every test pins a known input to a known expected output.
"""

from __future__ import annotations

import pytest

from llm_reliability_kit.faithfulness import faithfulness_score


class TestFaithfulnessScore:
    def test_fully_faithful_answer(self) -> None:
        """Answer whose sentences are well-contained in context → score 1.0."""
        context = "Paris is the capital of France. France is in Western Europe."
        answer = "Paris is the capital of France."
        result = faithfulness_score(answer, context)
        assert result == pytest.approx(1.0)

    def test_fully_unfaithful_answer(self) -> None:
        """Answer with zero token overlap with context → score 0.0."""
        context = "France is in Western Europe."
        # No tokens from the answer appear in the context
        answer = "Quantum entanglement enables faster-than-light communication."
        result = faithfulness_score(answer, context)
        assert result == pytest.approx(0.0)

    def test_empty_answer(self) -> None:
        """Empty answer → 1.0 (no sentences to be unsupported)."""
        assert faithfulness_score("", "Some context here.") == pytest.approx(1.0)

    def test_empty_context(self) -> None:
        """Empty context → 0.0 (nothing can be grounded in empty context)."""
        assert faithfulness_score("Any answer here.", "") == pytest.approx(0.0)

    def test_partial_faithfulness_known_value(self) -> None:
        """Two sentences, one supported, one not → 0.5.

        Context: contains 'Paris' and 'France'
        Sentence 1: 'Paris is in France' — containment check passes (most tokens in context)
        Sentence 2: 'Unicorns are mythical creatures' — no overlap with context → fails
        """
        context = "Paris is the capital of France and a major European city."
        answer = "Paris is in France. Unicorns are mythical creatures."
        result = faithfulness_score(answer, context)
        assert result == pytest.approx(0.5, abs=0.05)

    def test_high_threshold_makes_stricter(self) -> None:
        """A higher containment threshold should flag more sentences as unsupported."""
        context = "The dog ran fast."
        answer = "The dog ran."
        # At low threshold → supported; at high threshold → unsupported
        low = faithfulness_score(answer, context, threshold=0.1)
        high = faithfulness_score(answer, context, threshold=0.99)
        assert low >= high

    def test_pluggable_support_fn_always_true(self) -> None:
        """Custom support_fn that always returns True → score 1.0."""
        support_fn = lambda sentence, ctx: True  # noqa: E731
        result = faithfulness_score("Anything at all.", "Irrelevant context.", support_fn=support_fn)
        assert result == pytest.approx(1.0)

    def test_pluggable_support_fn_always_false(self) -> None:
        """Custom support_fn that always returns False → score 0.0."""
        support_fn = lambda sentence, ctx: False  # noqa: E731
        result = faithfulness_score("Paris is in France.", "Paris is in France.", support_fn=support_fn)
        assert result == pytest.approx(0.0)

    def test_range_always_0_to_1(self) -> None:
        """faithfulness_score must always be in [0, 1]."""
        test_cases = [
            ("Short answer.", "Short context."),
            ("A. B. C.", "alpha beta gamma"),
            ("Word word word.", "word word word"),
        ]
        for answer, context in test_cases:
            result = faithfulness_score(answer, context)
            assert 0.0 <= result <= 1.0, f"Out of range: {result}"

    def test_answer_identical_to_context(self) -> None:
        """Answer is the entire context → should score 1.0 (full containment)."""
        text = "The sky is blue and clouds are white."
        result = faithfulness_score(text, text)
        assert result == pytest.approx(1.0)
