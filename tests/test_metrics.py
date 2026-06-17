"""
tests/test_metrics.py — Unit tests for deterministic text-metric helpers.

Every test pins a known input to a known expected output.
"""

from __future__ import annotations

import pytest

from llm_reliability_kit.metrics import (
    hash_cosine,
    jaccard_similarity,
    normalized_containment,
    split_sentences,
)


def test_hash_cosine_is_process_stable_and_pinned():
    """CRC32-based embedding => exact, reproducible value across processes.

    With Python's PYTHONHASHSEED-salted builtin hash this exact assertion would
    fail in ~half of fresh processes; pinning it guards the determinism fix.
    """
    assert hash_cosine("the cat sat on the mat", "a cat sat on a mat") == pytest.approx(0.5, abs=1e-6)
    assert hash_cosine("identical text", "identical text") == pytest.approx(1.0)

# ---------------------------------------------------------------------------
# jaccard_similarity
# ---------------------------------------------------------------------------


class TestJaccardSimilarity:
    def test_identical_strings(self) -> None:
        """Identical strings must score 1.0."""
        assert jaccard_similarity("hello world", "hello world") == pytest.approx(1.0)

    def test_completely_different_strings(self) -> None:
        """No token overlap must score 0.0."""
        assert jaccard_similarity("cat dog", "sun moon") == pytest.approx(0.0)

    def test_partial_overlap(self) -> None:
        """'hello world' vs 'hello there': union={hello,world,there}, inter={hello} → 1/3."""
        result = jaccard_similarity("hello world", "hello there")
        assert result == pytest.approx(1 / 3, abs=1e-6)

    def test_case_insensitive(self) -> None:
        """Tokenisation is case-insensitive."""
        assert jaccard_similarity("Hello World", "hello world") == pytest.approx(1.0)

    def test_both_empty(self) -> None:
        """Two empty strings → 1.0 (identical empty sets)."""
        assert jaccard_similarity("", "") == pytest.approx(1.0)

    def test_one_empty(self) -> None:
        """One empty string → 0.0 (no overlap, non-empty union from other)."""
        assert jaccard_similarity("hello", "") == pytest.approx(0.0)

    def test_subset(self) -> None:
        """'a b' vs 'a b c': union=3, inter=2 → 2/3."""
        result = jaccard_similarity("a b", "a b c")
        assert result == pytest.approx(2 / 3, abs=1e-6)

    def test_known_value_three_tokens(self) -> None:
        """'the cat sat' vs 'the dog sat': union=4, inter=2 → 0.5."""
        result = jaccard_similarity("the cat sat", "the dog sat")
        assert result == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# hash_cosine
# ---------------------------------------------------------------------------


class TestHashCosine:
    def test_identical_strings(self) -> None:
        """Identical strings must score 1.0."""
        assert hash_cosine("foo bar baz", "foo bar baz") == pytest.approx(1.0)

    def test_completely_different_tokens(self) -> None:
        """Non-overlapping token sets → cosine should be near 0."""
        # The hash embedding may have accidental collisions, so we allow small slop.
        result = hash_cosine("alpha beta gamma", "delta epsilon zeta")
        assert result <= 0.3, f"Expected near 0, got {result}"

    def test_both_empty(self) -> None:
        """Both empty strings → 1.0."""
        assert hash_cosine("", "") == pytest.approx(1.0)

    def test_one_empty(self) -> None:
        """One empty, one non-empty → 0.0."""
        assert hash_cosine("hello", "") == pytest.approx(0.0)

    def test_range_clipped_non_negative(self) -> None:
        """Result must be in [0, 1]."""
        for a, b in [("abc xyz", "def uvw"), ("foo", "bar"), ("x y z", "z y x")]:
            result = hash_cosine(a, b)
            assert 0.0 <= result <= 1.0, f"Out of range for ({a!r}, {b!r}): {result}"

    def test_deterministic(self) -> None:
        """Same inputs always produce the same result."""
        r1 = hash_cosine("consistent input", "another consistent input")
        r2 = hash_cosine("consistent input", "another consistent input")
        assert r1 == r2

    def test_high_overlap_scores_high(self) -> None:
        """Strings with most tokens in common should score well above 0.5."""
        result = hash_cosine("the quick brown fox", "the quick brown fox jumps")
        assert result > 0.5


# ---------------------------------------------------------------------------
# normalized_containment
# ---------------------------------------------------------------------------


class TestNormalizedContainment:
    def test_full_containment(self) -> None:
        """All tokens in a are in b → 1.0."""
        assert normalized_containment("cat dog", "the cat and the dog ran") == pytest.approx(1.0)

    def test_no_containment(self) -> None:
        """No tokens in a appear in b → 0.0."""
        assert normalized_containment("alpha beta", "gamma delta epsilon") == pytest.approx(0.0)

    def test_partial_containment(self) -> None:
        """'cat fish' vs 'cat shark': tokens_a={cat,fish}, b={cat,shark} → 1/2."""
        result = normalized_containment("cat fish", "cat shark")
        assert result == pytest.approx(0.5, abs=1e-6)

    def test_empty_a(self) -> None:
        """Empty a → 1.0 (vacuous)."""
        assert normalized_containment("", "some text here") == pytest.approx(1.0)

    def test_empty_b(self) -> None:
        """Non-empty a, empty b → 0.0."""
        assert normalized_containment("something", "") == pytest.approx(0.0)

    def test_both_empty(self) -> None:
        """Both empty → 1.0 (vacuous)."""
        assert normalized_containment("", "") == pytest.approx(1.0)

    def test_case_insensitive(self) -> None:
        """Containment is case-insensitive."""
        assert normalized_containment("CAT", "cat dog") == pytest.approx(1.0)

    def test_known_exact_value(self) -> None:
        """'paris london' vs 'the city of paris': tokens_a={paris,london}, b={the,city,of,paris} → 1/2."""
        result = normalized_containment("paris london", "the city of paris")
        assert result == pytest.approx(0.5, abs=1e-6)


# ---------------------------------------------------------------------------
# split_sentences
# ---------------------------------------------------------------------------


class TestSplitSentences:
    def test_single_sentence_no_punctuation(self) -> None:
        """A sentence without terminal punctuation is returned as-is."""
        result = split_sentences("This has no period")
        assert result == ["This has no period"]

    def test_two_sentences(self) -> None:
        """Two sentences separated by '. ' are split correctly."""
        result = split_sentences("Hello world. How are you?")
        assert len(result) == 2
        assert result[0] == "Hello world."
        assert result[1] == "How are you?"

    def test_three_sentences(self) -> None:
        """Three sentence text produces three elements."""
        text = "First sentence. Second sentence! Third sentence?"
        result = split_sentences(text)
        assert len(result) == 3

    def test_empty_string(self) -> None:
        """Empty string → empty list."""
        assert split_sentences("") == []

    def test_strips_whitespace(self) -> None:
        """Leading/trailing whitespace is stripped from each sentence."""
        result = split_sentences("  Sentence one.  Sentence two.  ")
        assert all(s == s.strip() for s in result)
        assert len(result) == 2

    def test_no_empty_segments(self) -> None:
        """Result must contain no empty strings."""
        result = split_sentences("One. Two. Three.")
        assert all(s for s in result)
