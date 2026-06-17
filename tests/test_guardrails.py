"""
tests/test_guardrails.py — Unit tests for the threshold-based guardrail.
"""

from __future__ import annotations

from llm_reliability_kit.guardrails import flag


class TestFlag:
    def test_consistent_grounded_not_flagged(self) -> None:
        """Low HRI (consistent + grounded) → flag returns False."""
        context = "Paris is the capital of France."
        answer = "Paris is the capital of France."
        samples = [answer] * 4
        # HRI ≈ 0 → not flagged at default threshold 0.5
        assert flag(answer, context=context, samples=samples) is False

    def test_inconsistent_unfounded_flagged(self) -> None:
        """High HRI (inconsistent + ungrounded) → flag returns True."""
        context = "The sun is a star."
        answer = "Unicorns live on Mars."
        samples = ["alpha beta gamma", "uno dos tres", "eins zwei drei"]
        # HRI should be high → flagged
        assert flag(answer, context=context, samples=samples) is True

    def test_neither_context_nor_samples_at_default_threshold(self) -> None:
        """HRI = 0.5 when both absent; flag with default threshold 0.5 → True (>=)."""
        result = flag("Some answer.")
        # HRI=0.5, threshold=0.5, 0.5 >= 0.5 → True
        assert result is True

    def test_custom_threshold_permissive(self) -> None:
        """High threshold makes the guardrail permissive."""
        result = flag("Some answer.", threshold=0.99)
        # HRI=0.5 < 0.99 → not flagged
        assert result is False

    def test_custom_threshold_strict(self) -> None:
        """Zero threshold flags everything."""
        result = flag("Some answer.", threshold=0.0)
        assert result is True

    def test_flag_returns_bool(self) -> None:
        """flag always returns a plain Python bool."""
        result = flag("Answer.", context="Context.", samples=["s1", "s2"])
        assert isinstance(result, bool)
