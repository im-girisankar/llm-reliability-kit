# llm-reliability-kit — Project Rules for Claude

## Before claiming done
Always run `ruff check src tests` and `pytest` and confirm both pass.
Report the exact terminal output — do not paraphrase.

## Dependency rules
- Core library (`src/llm_reliability_kit/`) depends only on `numpy` + stdlib.
- Heavy/optional dependencies (`openai`, `sentence-transformers`, `langfuse`)
  must NEVER be imported at module top-level.  Use lazy imports inside methods
  or conditional blocks, always inside a try/except that raises a clear error.
- `pytest` must pass with ZERO network and ZERO optional extras installed.

## Every metric must be pinned
Every public metric function must have at least one unit test that:
1. Uses a hand-computed or provably deterministic expected value.
2. Asserts the result with `pytest.approx` or an exact equality.
3. Has a docstring explaining how the expected value was derived.

## Locked design decisions (do not change without updating tests)
| Decision | Value | Rationale |
|---|---|---|
| HRI consistency weight | 0.5 | Equal weighting is the uninformative prior |
| HRI faithfulness weight | 0.5 | Equal weighting is the uninformative prior |
| Default faithfulness threshold | 0.25 | Permissive default for lexical matching |
| Hash embedding dimension | 256 | Fast and sufficient for token-level hashing |
| HRI when both inputs absent | 0.5 | Maximally uncertain (middle of range) |

Changing any of the above requires updating BOTH the code and the locked-
value tests in `tests/test_hallucination.py`.

## Style
- Type-hint all public functions.
- Concise docstrings stating the metric range and meaning.
- No dead stubs in tested core (optional backends may raise ImportError).
- ruff line-length 100; lint select E,F,I,UP,B; ignore E501.
