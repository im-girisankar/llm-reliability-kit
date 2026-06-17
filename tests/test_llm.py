"""
tests/test_llm.py — Unit tests for Model Protocol, StubModel, and lazy imports.
"""

from __future__ import annotations

import pytest

from llm_reliability_kit.llm import Model, OpenAIModel, StubModel


class TestStubModel:
    def test_complete_returns_fixed_response(self) -> None:
        """StubModel.complete always returns the configured response."""
        stub = StubModel(response="42")
        assert stub.complete("What is the answer?") == "42"

    def test_sample_returns_n_copies(self) -> None:
        """StubModel.sample returns exactly n copies of the fixed response."""
        stub = StubModel(response="hello")
        samples = stub.sample("any prompt", n=5)
        assert samples == ["hello"] * 5

    def test_sample_default_n(self) -> None:
        """StubModel.sample default n=5."""
        stub = StubModel()
        assert len(stub.sample("x")) == 5

    def test_sample_n_one(self) -> None:
        """StubModel.sample with n=1 returns a list of length 1."""
        stub = StubModel(response="single")
        assert stub.sample("q", n=1) == ["single"]

    def test_default_response(self) -> None:
        """StubModel default response is a non-empty string."""
        stub = StubModel()
        assert stub.complete("anything") != ""

    def test_prompt_does_not_affect_output(self) -> None:
        """Different prompts produce the same fixed response."""
        stub = StubModel(response="constant")
        assert stub.complete("prompt A") == stub.complete("prompt B")

    def test_stub_satisfies_model_protocol(self) -> None:
        """StubModel is a runtime instance of the Model Protocol."""
        stub = StubModel()
        assert isinstance(stub, Model)


class TestModelProtocol:
    def test_custom_class_satisfies_protocol(self) -> None:
        """Any class with complete and sample satisfies Model."""

        class MyModel:
            def complete(self, prompt: str) -> str:
                return "done"

            def sample(self, prompt: str, n: int = 5) -> list[str]:
                return ["done"] * n

        assert isinstance(MyModel(), Model)

    def test_missing_method_fails_protocol(self) -> None:
        """A class without sample does not satisfy Model at runtime."""

        class Incomplete:
            def complete(self, prompt: str) -> str:
                return "done"

        # Model Protocol requires both methods; Incomplete is missing sample
        assert not isinstance(Incomplete(), Model)


class TestOpenAIModelLazyImport:
    def test_class_importable_without_openai(self) -> None:
        """OpenAIModel can be imported even if openai is not installed."""
        # The import at the top of this file already proves this.
        assert OpenAIModel is not None

    def test_complete_raises_import_error_without_openai(self) -> None:
        """OpenAIModel.complete raises ImportError if openai is absent."""
        import sys

        # Temporarily mask openai if it happens to be installed
        openai_backup = sys.modules.get("openai")
        sys.modules["openai"] = None  # type: ignore[assignment]

        model = OpenAIModel()
        try:
            with pytest.raises((ImportError, TypeError)):
                model.complete("test")
        finally:
            if openai_backup is not None:
                sys.modules["openai"] = openai_backup
            elif "openai" in sys.modules:
                del sys.modules["openai"]

    def test_complete_raises_runtime_error_without_api_key(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """OpenAIModel raises RuntimeError when OPENAI_API_KEY is not set."""
        # Only runs if openai package is installed; skip otherwise
        pytest.importorskip("openai")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        model = OpenAIModel()
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
            model.complete("test")
