"""
tests/test_consistency.py — Unit tests for self-consistency scoring.

Every test pins a known input to a known/bounded expected output.
"""

from __future__ import annotations

import pytest

from llm_reliability_kit.consistency import consistency_score, hallucination_risk
from llm_reliability_kit.metrics import jaccard_similarity


class TestConsistencyScore:
    def test_identical_samples_score_one(self) -> None:
        """Identical samples must produce consistency = 1.0."""
        samples = ["The capital of France is Paris."] * 4
        assert consistency_score(samples) == pytest.approx(1.0)

    def test_completely_different_samples_score_near_zero(self) -> None:
        """Samples with no token overlap → consistency near 0."""
        samples = ["alpha beta gamma", "delta epsilon zeta", "uno dos tres"]
        result = consistency_score(samples)
        assert result < 0.1, f"Expected near 0, got {result}"

    def test_single_sample_returns_one(self) -> None:
        """Edge case: one sample → 1.0 (no pairs to disagree)."""
        assert consistency_score(["only one answer"]) == pytest.approx(1.0)

    def test_empty_samples_returns_one(self) -> None:
        """Edge case: zero samples → 1.0 (vacuously consistent)."""
        assert consistency_score([]) == pytest.approx(1.0)

    def test_two_sample_exact_value(self) -> None:
        """Known value: two samples with known Jaccard.
        'cat dog' vs 'cat fish': union={cat,dog,fish}, inter={cat} → 1/3.
        With one pair, consistency = 1/3.
        """
        s1 = "cat dog"
        s2 = "cat fish"
        expected = jaccard_similarity(s1, s2)  # 1/3
        result = consistency_score([s1, s2])
        assert result == pytest.approx(expected, abs=1e-6)

    def test_three_samples_mean_of_pairs(self) -> None:
        """Known value: three pairwise Jaccards averaged.
        a='a b', b='a c', c='b c'
        J(a,b)= {a}/{a,b,c} = 1/3
        J(a,c)= {b}/{a,b,c} = 1/3
        J(b,c)= {c}/{a,b,c} = 1/3
        Mean = 1/3
        """
        result = consistency_score(["a b", "a c", "b c"])
        assert result == pytest.approx(1 / 3, abs=1e-6)

    def test_partial_overlap_bounded(self) -> None:
        """Partial-overlap samples → score strictly between 0 and 1."""
        samples = ["Paris is the capital of France.", "France's capital city is Paris.", "Lyon is in France."]
        result = consistency_score(samples)
        assert 0.0 < result < 1.0

    def test_custom_similarity_fn(self) -> None:
        """Pluggable similarity function is used instead of the default."""
        # Always-1 similarity → score must be 1.0
        always_one = lambda a, b: 1.0  # noqa: E731
        samples = ["totally different", "nothing in common", "yet another answer"]
        assert consistency_score(samples, similarity_fn=always_one) == pytest.approx(1.0)

    def test_range_always_0_to_1(self) -> None:
        """consistency_score must always be in [0, 1]."""
        test_cases = [
            ["a", "b", "c"],
            ["foo bar", "foo baz", "qux quux"],
            ["x", "x"],
            ["one two three", "one two", "one"],
        ]
        for samples in test_cases:
            result = consistency_score(samples)
            assert 0.0 <= result <= 1.0, f"Out of range for {samples}: {result}"


class TestHallucinationRisk:
    def test_risk_plus_consistency_equals_one(self) -> None:
        """hallucination_risk + consistency_score == 1.0 for any input."""
        samples = ["The sky is blue.", "The sky is not green.", "The sky appears blue."]
        c = consistency_score(samples)
        r = hallucination_risk(samples)
        assert c + r == pytest.approx(1.0, abs=1e-9)

    def test_identical_samples_risk_zero(self) -> None:
        """Perfectly consistent samples → risk = 0.0."""
        samples = ["same answer"] * 3
        assert hallucination_risk(samples) == pytest.approx(0.0)

    def test_disjoint_samples_risk_near_one(self) -> None:
        """Completely different samples → risk near 1.0."""
        samples = ["alpha beta gamma delta", "uno dos tres cuatro", "eins zwei drei vier"]
        result = hallucination_risk(samples)
        assert result > 0.9, f"Expected near 1.0, got {result}"
