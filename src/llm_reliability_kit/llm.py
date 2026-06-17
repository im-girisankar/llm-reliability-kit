"""
llm.py — Model Protocol and concrete implementations.

Defines the ``Model`` Protocol that all model adapters implement, a
deterministic ``StubModel`` for testing and demos, and an optional
``OpenAIModel`` that wraps the OpenAI SDK (lazy import — never imported
at module level, so pytest works without the openai package installed).

Public API
----------
Model           Protocol: .complete(prompt) -> str
                          .sample(prompt, n) -> list[str]
StubModel       Deterministic stub for tests and zero-network demos.
OpenAIModel     Wraps openai.OpenAI; requires openai package + OPENAI_API_KEY.
"""

from __future__ import annotations

import os
from typing import (  # Protocol/runtime_checkable not in collections.abc until 3.12
    Protocol,
    runtime_checkable,
)

# ---------------------------------------------------------------------------
# Model Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Model(Protocol):
    """Protocol for LLM backends consumed by the eval harness.

    Implementations must provide at least one of ``complete`` or ``sample``.
    Both are defined here; concrete classes may raise ``NotImplementedError``
    for the method they do not support.
    """

    def complete(self, prompt: str) -> str:
        """Return a single completion for *prompt*."""
        ...

    def sample(self, prompt: str, n: int = 5) -> list[str]:
        """Return *n* independent completions for *prompt*."""
        ...


# ---------------------------------------------------------------------------
# StubModel — deterministic, zero-network
# ---------------------------------------------------------------------------


class StubModel:
    """Deterministic stub model for testing and offline demos.

    ``complete`` always returns a fixed response (optionally configurable).
    ``sample`` returns the fixed response repeated *n* times (fully consistent,
    so self-consistency will score 1.0 — useful for baseline testing).

    Parameters
    ----------
    response:
        The string that ``complete`` and ``sample`` will always return.
        Defaults to a generic placeholder.
    """

    def __init__(self, response: str = "The answer is 42.") -> None:
        self._response = response

    def complete(self, prompt: str) -> str:  # noqa: ARG002
        """Return the fixed stub response (prompt is ignored)."""
        return self._response

    def sample(self, prompt: str, n: int = 5) -> list[str]:  # noqa: ARG002
        """Return *n* copies of the fixed stub response."""
        return [self._response] * n


# ---------------------------------------------------------------------------
# OpenAIModel — optional, lazy import
# ---------------------------------------------------------------------------


class OpenAIModel:
    """Thin wrapper around ``openai.OpenAI`` for use with the eval harness.

    The ``openai`` package is imported lazily inside each method, so the
    class can be defined without the package being installed.  An
    ``ImportError`` is raised (with an actionable message) at call time if
    the package is absent.

    The ``OPENAI_API_KEY`` environment variable must be set; a ``RuntimeError``
    is raised (with an actionable message) if it is missing.

    Parameters
    ----------
    model:
        OpenAI model identifier, e.g. ``"gpt-4o"`` or ``"gpt-4o-mini"``.
    temperature:
        Sampling temperature for ``sample``; ``complete`` uses temperature 0.
    max_tokens:
        Maximum output tokens per call.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens

    def _client(self):  # type: ignore[return]  # lazy import
        try:
            import openai  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for OpenAIModel. "
                "Install it with: pip install llm-reliability-kit[llm]"
            ) from exc
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is not set. "
                "Export it before using OpenAIModel."
            )
        return openai.OpenAI(api_key=api_key)

    def complete(self, prompt: str) -> str:
        """Return a single deterministic completion (temperature=0)."""
        client = self._client()
        resp = client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=self._max_tokens,
        )
        return resp.choices[0].message.content or ""

    def sample(self, prompt: str, n: int = 5) -> list[str]:
        """Return *n* independent sampled completions."""
        client = self._client()
        resp = client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            n=n,
        )
        return [choice.message.content or "" for choice in resp.choices]
