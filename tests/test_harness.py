"""
tests/test_harness.py — Unit tests for the eval harness and report renderers.
"""

from __future__ import annotations

import json

import pytest

from llm_reliability_kit.hallucination import hri as _hri_fn
from llm_reliability_kit.harness import (
    CaseResult,
    EvalCase,
    Report,
    run_eval,
    write_json,
    write_markdown,
)
from llm_reliability_kit.llm import StubModel


def _hri_metric(answer: str, context: str | None, samples: list[str] | None) -> float:
    return _hri_fn(answer, context=context, samples=samples)


class TestRunEval:
    def test_single_case_produces_report(self) -> None:
        """run_eval returns a Report with one CaseResult."""
        cases = [EvalCase(prompt="What is 2+2?", id="q1")]
        model = StubModel(response="4")
        report = run_eval(cases, model, [("hri", _hri_metric)], n_samples=2)
        assert len(report.results) == 1
        assert "hri" in report.aggregate

    def test_aggregate_mean_computed(self) -> None:
        """Aggregate means are computed correctly for two identical cases."""
        cases = [
            EvalCase(prompt="A?", id="c1"),
            EvalCase(prompt="B?", id="c2"),
        ]
        model = StubModel(response="constant")
        report = run_eval(cases, model, [("hri", _hri_metric)], n_samples=2)
        # Both cases produce same score; mean == that score
        scores = [r.scores["hri"] for r in report.results]
        expected_mean = sum(scores) / len(scores)
        assert report.aggregate["hri"] == pytest.approx(expected_mean, abs=1e-9)

    def test_multiple_metrics(self) -> None:
        """Multiple metric functions are all evaluated."""
        always_zero = lambda a, c, s: 0.0  # noqa: E731
        always_one = lambda a, c, s: 1.0  # noqa: E731
        cases = [EvalCase(prompt="Q?")]
        model = StubModel()
        report = run_eval(cases, model, [("zero", always_zero), ("one", always_one)], n_samples=1)
        assert report.aggregate["zero"] == pytest.approx(0.0)
        assert report.aggregate["one"] == pytest.approx(1.0)

    def test_context_passed_to_metric(self) -> None:
        """Context provided on EvalCase is forwarded to metric functions."""
        received: list[str | None] = []

        def capture_metric(answer: str, context: str | None, samples: list[str] | None) -> float:
            received.append(context)
            return 0.0

        cases = [EvalCase(prompt="Q?", context="some context")]
        model = StubModel()
        run_eval(cases, model, [("cap", capture_metric)], n_samples=1)
        assert received == ["some context"]

    def test_empty_cases_returns_empty_report(self) -> None:
        """Zero cases → empty report with empty aggregate."""
        model = StubModel()
        report = run_eval([], model, [("hri", _hri_metric)])
        assert report.results == []


class TestWriteMarkdown:
    def test_returns_string(self) -> None:
        """write_markdown returns a string."""
        report = Report()
        assert isinstance(write_markdown(report), str)

    def test_contains_aggregate_section(self) -> None:
        """Markdown output contains the Aggregate Scores heading."""
        report = Report(aggregate={"hri": 0.42})
        md = write_markdown(report)
        assert "Aggregate" in md
        assert "0.4200" in md

    def test_contains_per_case_table(self) -> None:
        """Per-case results appear in the markdown table."""
        case = EvalCase(prompt="Test prompt", id="test-1")
        result = CaseResult(case=case, answer="Test answer", samples=[], scores={"hri": 0.3})
        report = Report(results=[result], aggregate={"hri": 0.3})
        md = write_markdown(report)
        assert "test-1" in md
        assert "Per-Case" in md

    def test_metadata_included(self) -> None:
        """Metadata dict is rendered in the markdown output."""
        report = Report(metadata={"model": "StubModel", "version": "0.1.0"})
        md = write_markdown(report)
        assert "StubModel" in md
        assert "0.1.0" in md


class TestWriteJson:
    def test_returns_valid_json(self) -> None:
        """write_json returns valid JSON."""
        report = Report(aggregate={"hri": 0.5})
        text = write_json(report)
        parsed = json.loads(text)
        assert "aggregate" in parsed
        assert parsed["aggregate"]["hri"] == pytest.approx(0.5)

    def test_results_serialised(self) -> None:
        """Per-case results appear in the JSON output."""
        case = EvalCase(prompt="Who?", id="id1")
        result = CaseResult(case=case, answer="Nobody", samples=[], scores={"hri": 0.1})
        report = Report(results=[result], aggregate={"hri": 0.1})
        text = write_json(report)
        parsed = json.loads(text)
        assert len(parsed["results"]) == 1
        assert parsed["results"][0]["id"] == "id1"
        assert parsed["results"][0]["answer"] == "Nobody"

    def test_write_to_file(self, tmp_path) -> None:
        """write_json writes to file when path is provided."""
        report = Report(aggregate={"hri": 0.25})
        out_path = str(tmp_path / "report.json")
        write_json(report, path=out_path)
        with open(out_path) as fh:
            parsed = json.load(fh)
        assert parsed["aggregate"]["hri"] == pytest.approx(0.25)
