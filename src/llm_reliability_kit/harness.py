"""
harness.py — Eval harness for running reliability metrics over a dataset.

Takes an iterable of evaluation cases, a Model, and a list of metric
functions; runs them and returns a structured Report.

Public API
----------
EvalCase        dataclass for one evaluation case
MetricFn        type alias for a callable metric function
Report          dataclass holding per-case scores + aggregate means
run_eval        Run the harness and produce a Report
write_markdown  Render a Report as a Markdown string
write_json      Render a Report as a JSON string (or write to file)

No network I/O is performed by this module.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field

from llm_reliability_kit.llm import Model

# A metric function takes (answer, context, samples) and returns a float.
# All three are optional — metrics use only what they need.
MetricFn = Callable[[str, str | None, list[str] | None], float]


@dataclass
class EvalCase:
    """A single evaluation case for the harness.

    Parameters
    ----------
    prompt:
        The user prompt / question.
    context:
        Optional retrieved / reference text (for RAG faithfulness).
    reference:
        Optional gold-standard answer (reserved for future exact-match metrics).
    id:
        Optional string identifier for the case.
    """

    prompt: str
    context: str | None = None
    reference: str | None = None
    id: str | None = None


@dataclass
class CaseResult:
    """Scores for a single eval case."""

    case: EvalCase
    answer: str
    samples: list[str]
    scores: dict[str, float] = field(default_factory=dict)


@dataclass
class Report:
    """Aggregated results from one eval run.

    Attributes
    ----------
    results:
        Per-case ``CaseResult`` objects.
    aggregate:
        Mean score per metric across all cases.
    metadata:
        Arbitrary key-value pairs (model name, timestamp, etc.).
    """

    results: list[CaseResult] = field(default_factory=list)
    aggregate: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)


def run_eval(
    cases: list[EvalCase],
    model: Model,
    metrics: list[tuple[str, MetricFn]],
    n_samples: int = 5,
) -> Report:
    """Run an evaluation over a list of cases.

    Parameters
    ----------
    cases:
        List of ``EvalCase`` objects to evaluate.
    model:
        A ``Model``-protocol-compatible instance.  ``sample`` is called for
        self-consistency; ``complete`` is used for the primary answer.
    metrics:
        List of ``(name, fn)`` tuples.  Each ``fn`` has signature
        ``(answer: str, context: str | None, samples: list[str] | None) -> float``.
    n_samples:
        Number of independent samples to draw per case (for consistency).

    Returns
    -------
    Report with per-case scores and aggregate means.
    """
    results: list[CaseResult] = []
    metric_names = [name for name, _ in metrics]

    for case in cases:
        # Draw samples for self-consistency
        try:
            samples = model.sample(case.prompt, n=n_samples)
        except NotImplementedError:
            samples = []

        # Primary answer (first sample, or fall back to complete)
        if samples:
            answer = samples[0]
        else:
            answer = model.complete(case.prompt)

        scores: dict[str, float] = {}
        for name, fn in metrics:
            try:
                scores[name] = fn(answer, case.context, samples if samples else None)
            except Exception as exc:  # noqa: BLE001
                # Surface metric errors gracefully rather than crashing the run
                scores[name] = float("nan")
                scores[f"{name}_error"] = str(exc)  # type: ignore[assignment]

        results.append(CaseResult(case=case, answer=answer, samples=samples, scores=scores))

    # Aggregate means (skip NaN)
    aggregate: dict[str, float] = {}
    for name in metric_names:
        vals = [r.scores[name] for r in results if name in r.scores]
        finite = [v for v in vals if v == v]  # filter NaN
        aggregate[name] = sum(finite) / len(finite) if finite else float("nan")

    return Report(results=results, aggregate=aggregate)


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------


def write_markdown(report: Report) -> str:
    """Render a Report as a Markdown string.

    Returns a human-readable table of per-case scores plus a summary row.
    """
    lines: list[str] = ["# LLM Reliability Eval Report", ""]

    # Metadata
    if report.metadata:
        lines.append("## Metadata")
        lines.append("")
        for k, v in report.metadata.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

    # Aggregate
    lines.append("## Aggregate Scores")
    lines.append("")
    for name, val in report.aggregate.items():
        lines.append(f"- **{name}**: {val:.4f}")
    lines.append("")

    # Per-case table
    if not report.results:
        return "\n".join(lines)

    metric_names = [k for k in report.results[0].scores if not k.endswith("_error")]
    header = ["Case", "Answer (preview)"] + metric_names
    lines.append("## Per-Case Results")
    lines.append("")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")

    for r in report.results:
        case_id = r.case.id or r.case.prompt[:30].replace("|", "\\|")
        answer_preview = r.answer[:40].replace("|", "\\|").replace("\n", " ")
        score_cells = [f"{r.scores.get(m, float('nan')):.3f}" for m in metric_names]
        lines.append("| " + " | ".join([case_id, answer_preview] + score_cells) + " |")

    lines.append("")
    return "\n".join(lines)


def write_json(report: Report, path: str | None = None) -> str:
    """Render a Report as a JSON string.

    Parameters
    ----------
    report:
        The Report to serialize.
    path:
        If provided, also write the JSON to this file path.

    Returns
    -------
    JSON string.
    """

    def _case_to_dict(r: CaseResult) -> dict:
        return {
            "id": r.case.id,
            "prompt": r.case.prompt,
            "context": r.case.context,
            "reference": r.case.reference,
            "answer": r.answer,
            "scores": r.scores,
        }

    payload = {
        "aggregate": report.aggregate,
        "metadata": report.metadata,
        "results": [_case_to_dict(r) for r in report.results],
    }
    text = json.dumps(payload, indent=2)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
    return text
