"""
llm-reliability-kit
===================
Black-box reliability, evaluation metrics, and guardrails for LLM outputs.

This library is the deployable counterpart to the activation-probing
hallucination-detection thesis (github.com/im-girisankar/hallucination-detection-probing).
It works on plain text in / text out — no model internals required.

Core modules
------------
metrics         Deterministic text-metric helpers (Jaccard, cosine, containment)
consistency     Self-consistency / SelfCheckGPT-style scoring
faithfulness    RAG groundedness / faithfulness scoring
hallucination   Hallucination Risk Index (HRI) combining the above
llm             Model Protocol, StubModel, and optional OpenAIModel
harness         Eval harness: run cases, collect Report, export markdown/JSON
guardrails      Threshold-based flagging via HRI
cli             Command-line interface: `python -m llm_reliability_kit.cli`
"""

from llm_reliability_kit.consistency import consistency_score, hallucination_risk
from llm_reliability_kit.faithfulness import faithfulness_score
from llm_reliability_kit.guardrails import flag
from llm_reliability_kit.hallucination import hri

__all__ = [
    "consistency_score",
    "hallucination_risk",
    "faithfulness_score",
    "hri",
    "flag",
]
