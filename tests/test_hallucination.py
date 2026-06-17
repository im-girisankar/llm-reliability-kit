"""
tests/test_hallucination.py — Unit tests for the Hallucination Risk Index (HRI).

Pins known inputs to expected ranges/values based on the documented
weight formula: HRI = 0.5 * consistency_risk + 0.5 * (1 - faithfulness).
"""

from __future__ import annotations

import pytest

from llm_reliability_kit.hallucination import ActivationProbe, hri


class TestHRI:
    def test_both_absent_returns_half(self) -> None:
        """When neither context nor samples provided → HRI = 0.5."""
        result = hri("Some answer.")
        assert result == pytest.approx(0.5)

    def test_context_only_grounded_near_zero(self) -> None:
        """Answer grounded in context → low HRI."""
        context = "Paris is the capital of France and has the Eiffel Tower."
        answer = "Paris is in France and has the Eiffel Tower."
        result = hri(answer, context=context)
        # faithfulness should be high → HRI (=1-faith) should be low
        assert result < 0.4, f"Expected low HRI for grounded answer, got {result}"

    def test_context_only_ungrounded_near_one(self) -> None:
        """Answer with no relation to context → HRI near 1.0."""
        context = "The Great Wall of China was built over many centuries."
        answer = "Quantum mechanics governs subatomic particles."
        result = hri(answer, context=context)
        assert result > 0.6, f"Expected high HRI for ungrounded answer, got {result}"

    def test_samples_only_consistent_near_zero(self) -> None:
        """Identical samples → consistency risk = 0 → HRI = 0."""
        answer = "The answer is Paris."
        samples = ["The answer is Paris."] * 4
        result = hri(answer, samples=samples)
        assert result == pytest.approx(0.0)

    def test_samples_only_inconsistent_near_one(self) -> None:
        """Completely disjoint samples → consistency risk ≈ 1 → HRI ≈ 1."""
        answer = "alpha beta"
        samples = ["alpha beta gamma delta", "uno dos tres cuatro", "eins zwei drei vier"]
        result = hri(answer, samples=samples)
        assert result > 0.9, f"Expected high HRI for inconsistent samples, got {result}"

    def test_both_components_combined(self) -> None:
        """With both context and samples, HRI is the weighted average."""
        # Perfect consistency + perfect faithfulness → HRI = 0
        context = "Paris is the capital city of France."
        answer = "Paris is the capital city of France."
        samples = [answer] * 3
        result = hri(answer, context=context, samples=samples)
        # consistency_risk = 0, faithfulness = 1 → unfaith = 0 → HRI = 0
        assert result == pytest.approx(0.0, abs=0.05)

    def test_combined_weights_formula(self) -> None:
        """Verify the locked weight formula: 0.5 * c_risk + 0.5 * (1-faith).

        With disjoint samples (c_risk ≈ 1) and grounded answer (faith ≈ 1):
        HRI should be roughly 0.5 * 1 + 0.5 * 0 = 0.5.
        """
        context = "Paris is the capital of France and has the Eiffel Tower."
        answer = "Paris is in France and has the Eiffel Tower."
        # Completely disjoint samples → high consistency risk
        samples = ["alpha beta gamma delta epsilon", "uno dos tres cuatro cinco", "eins zwei drei vier funf"]
        result = hri(answer, context=context, samples=samples)
        # Should be close to midpoint (faith component pushes down, consistency pushes up)
        assert 0.3 < result < 0.8, f"Expected mid-range HRI, got {result}"

    def test_range_always_0_to_1(self) -> None:
        """HRI must always be in [0, 1]."""
        cases = [
            ("answer", None, None),
            ("answer", "context here", None),
            ("answer", None, ["s1", "s2", "s3"]),
            ("answer", "context here", ["s1", "s2", "s3"]),
        ]
        for answer, context, samples in cases:
            result = hri(answer, context=context, samples=samples)
            assert 0.0 <= result <= 1.0, f"Out of range: {result}"


class TestActivationProbeProtocol:
    def test_protocol_is_runtime_checkable(self) -> None:
        """ActivationProbe is a runtime-checkable Protocol."""

        class FakeProbe:
            def probe(self, prompt: str, response: str) -> float:
                return 0.0

        probe = FakeProbe()
        assert isinstance(probe, ActivationProbe)

    def test_missing_probe_method_fails_isinstance(self) -> None:
        """Object without probe() does not satisfy ActivationProbe."""

        class NotAProbe:
            pass

        assert not isinstance(NotAProbe(), ActivationProbe)
