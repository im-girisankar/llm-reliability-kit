"""
cli.py — Command-line interface for llm-reliability-kit.

Usage
-----
Evaluate a JSONL file of cases with the built-in StubModel:

    python -m llm_reliability_kit.cli eval cases.jsonl
    python -m llm_reliability_kit.cli eval cases.jsonl --out report.md

Each line of *cases.jsonl* must be a JSON object with at least a ``prompt``
key.  Optional keys: ``context``, ``reference``, ``id``.

Example case line:
    {"id": "q1", "prompt": "What is the capital of France?", "context": "France is a country in Europe. Its capital is Paris."}

Real model
----------
To use a real model, set OPENAI_API_KEY and pass --model openai:

    OPENAI_API_KEY=sk-... python -m llm_reliability_kit.cli eval cases.jsonl --model openai

This runs OpenAIModel with gpt-4o-mini.  Install the optional extra first:
    pip install llm-reliability-kit[llm]

Entry point
-----------
Also available as ``llmrk eval ...`` after installation.
"""

from __future__ import annotations

import argparse
import json
import sys

from llm_reliability_kit.hallucination import hri as _hri_fn
from llm_reliability_kit.harness import EvalCase, Report, run_eval, write_json, write_markdown
from llm_reliability_kit.llm import StubModel


def _load_cases(path: str) -> list[EvalCase]:
    """Load evaluation cases from a JSONL file."""
    cases: list[EvalCase] = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"WARNING: line {lineno} is not valid JSON — skipped ({exc})", file=sys.stderr)
                continue
            if "prompt" not in obj:
                print(f"WARNING: line {lineno} has no 'prompt' key — skipped", file=sys.stderr)
                continue
            cases.append(
                EvalCase(
                    prompt=obj["prompt"],
                    context=obj.get("context"),
                    reference=obj.get("reference"),
                    id=obj.get("id", str(lineno)),
                )
            )
    return cases


def _build_model(model_arg: str):
    """Construct the model from the CLI --model flag."""
    if model_arg == "stub":
        return StubModel()
    if model_arg == "openai":
        # Lazy import — clean error if not installed
        from llm_reliability_kit.llm import OpenAIModel  # noqa: PLC0415

        return OpenAIModel()
    print(f"ERROR: unknown model '{model_arg}'. Use 'stub' or 'openai'.", file=sys.stderr)
    sys.exit(1)


# Metric adapter: wrap hri() into the (answer, context, samples) -> float signature
def _hri_metric(answer: str, context: str | None, samples: list[str] | None) -> float:
    return _hri_fn(answer, context=context, samples=samples)


def _cmd_eval(args: argparse.Namespace) -> None:
    """Handle the ``eval`` subcommand."""
    print(f"Loading cases from: {args.cases}", file=sys.stderr)
    cases = _load_cases(args.cases)
    if not cases:
        print("ERROR: no valid cases found in the input file.", file=sys.stderr)
        sys.exit(1)
    print(f"Loaded {len(cases)} case(s).", file=sys.stderr)

    model = _build_model(args.model)
    print(f"Using model: {type(model).__name__}", file=sys.stderr)

    metrics = [("hri", _hri_metric)]
    report: Report = run_eval(cases, model, metrics, n_samples=args.samples)
    report.metadata["model"] = type(model).__name__
    report.metadata["cases_file"] = args.cases
    report.metadata["n_samples"] = str(args.samples)

    if args.out and args.out.endswith(".json"):
        output = write_json(report, path=args.out)
    else:
        output = write_markdown(report)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(output)

    if not args.out:
        print(output)
    else:
        print(f"Report written to: {args.out}", file=sys.stderr)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmrk",
        description="llm-reliability-kit — black-box LLM reliability evaluation",
    )
    subparsers = parser.add_subparsers(dest="command")

    eval_parser = subparsers.add_parser("eval", help="Evaluate a JSONL file of cases")
    eval_parser.add_argument("cases", help="Path to JSONL file of evaluation cases")
    eval_parser.add_argument(
        "--out",
        default=None,
        help="Output file path (.md or .json).  Defaults to stdout (markdown).",
    )
    eval_parser.add_argument(
        "--model",
        default="stub",
        choices=["stub", "openai"],
        help="Model to use: 'stub' (default, zero-network) or 'openai' (requires OPENAI_API_KEY).",
    )
    eval_parser.add_argument(
        "--samples",
        type=int,
        default=3,
        help="Number of samples per case for self-consistency (default 3).",
    )
    return parser


def main() -> None:
    """Entry point for the ``llmrk`` console script."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "eval":
        _cmd_eval(args)
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
