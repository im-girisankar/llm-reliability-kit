# llm-reliability-kit

> **Black-box reliability, eval metrics, and guardrails for LLM outputs.**
> No model internals required — works on text in / text out.

This library is the productized, deployable counterpart to the M.Tech thesis on hallucination detection using model activations:
**[github.com/im-girisankar/hallucination-detection-probing](https://github.com/im-girisankar/hallucination-detection-probing)**

The thesis probes *internal activations* to detect hallucinations.  This library achieves similar goals using only the text the model produces — making it model-agnostic and production-ready without access to model internals.

---

## Eval Flow

```mermaid
flowchart LR
    subgraph Input
        P[Prompt] --> M[Model]
        C[Context\n optional]
    end

    subgraph Sampling
        M -->|complete| A[Answer]
        M -->|sample ×N| S[Samples\n for consistency]
    end

    subgraph Metrics
        A & S --> CS[consistency_score]
        A & C --> FS[faithfulness_score]
        CS & FS --> HRI[hri\n Hallucination\n Risk Index]
    end

    subgraph Output
        HRI --> G[guardrail\n flag]
        HRI --> R[Report\n markdown / json]
    end
```

---

## Metrics

| Name | Module | What it measures | Range |
|---|---|---|---|
| `jaccard_similarity` | `metrics` | Token-set overlap between two strings | [0, 1] |
| `hash_cosine` | `metrics` | Cosine similarity via deterministic hash embeddings | [0, 1] |
| `normalized_containment` | `metrics` | Fraction of string A's tokens found in string B | [0, 1] |
| `consistency_score` | `consistency` | Mean pairwise similarity across sampled answers | [0, 1] |
| `hallucination_risk` | `consistency` | 1 − consistency_score | [0, 1] |
| `faithfulness_score` | `faithfulness` | Fraction of answer sentences supported by context | [0, 1] |
| `hri` | `hallucination` | Composite Hallucination Risk Index | [0, 1] |

### HRI formula (locked weights)

```
HRI = 0.5 × consistency_risk  +  0.5 × (1 − faithfulness_score)
```

- When **only context** is available: `HRI = 1 − faithfulness_score`
- When **only samples** are available: `HRI = consistency_risk`
- When **neither** is available: `HRI = 0.5` (maximally uncertain)

---

## Acceptance Criteria (locked)

- `pytest` passes with **zero network**, **no API key**, and without any heavy library installed.
- `ruff check src tests` is clean (line-length 100; select E,F,I,UP,B; ignore E501).
- Core runs on **numpy + pytest + stdlib only**.
- Every metric has at least one unit test pinning a **known input → known score**.

---

## Quickstart

### Zero-dependency path (StubModel, no API key)

```bash
pip install llm-reliability-kit
```

```python
from llm_reliability_kit import consistency_score, faithfulness_score, hri, flag

# Self-consistency scoring
samples = [
    "Paris is the capital of France.",
    "The capital of France is Paris.",
    "France's capital city is Paris.",
]
print(consistency_score(samples))   # → high (≈ 0.5–0.8)

# Faithfulness / groundedness
context = "Paris is the capital and most populous city of France."
answer  = "Paris is the capital of France."
print(faithfulness_score(answer, context))  # → 1.0

# Composite Hallucination Risk Index
print(hri(answer, context=context, samples=samples))  # → low

# Guardrail
print(flag(answer, context=context, samples=samples, threshold=0.5))  # → False
```

### CLI (StubModel, offline, zero API key)

```bash
# Create a small test file
echo '{"id": "q1", "prompt": "What is the capital of France?", "context": "Paris is the capital of France."}' > cases.jsonl

# Run eval — uses StubModel by default, no network
llmrk eval cases.jsonl
# or: python -m llm_reliability_kit.cli eval cases.jsonl

# Write to markdown
llmrk eval cases.jsonl --out report.md

# Write to JSON
llmrk eval cases.jsonl --out report.json
```

### Real model path (OpenAI)

```bash
pip install "llm-reliability-kit[llm]"
export OPENAI_API_KEY=sk-...
llmrk eval cases.jsonl --model openai --out report.md
```

Or in Python:

```python
from llm_reliability_kit.llm import OpenAIModel
from llm_reliability_kit.harness import EvalCase, run_eval, write_markdown
from llm_reliability_kit.hallucination import hri

def hri_metric(answer, context, samples):
    return hri(answer, context=context, samples=samples)

model  = OpenAIModel(model="gpt-4o-mini")
cases  = [EvalCase(prompt="What is the speed of light?", context="Light travels at ~3×10⁸ m/s.")]
report = run_eval(cases, model, [("hri", hri_metric)])
print(write_markdown(report))
```

---

## How it works

### Self-consistency (SelfCheckGPT-style)

The model is sampled *N* times for the same prompt.  If answers diverge significantly (measured by token-Jaccard or optional embedding cosine), the model may be confabulating.  Consistent answers are a necessary (but not sufficient) condition for factual accuracy.

Default similarity: **token-set Jaccard** — deterministic, zero-dep.
Upgrade path: pass any `(a, b) -> float` as `similarity_fn`.

### Faithfulness / groundedness (RAG)

Answer sentences are split and each is checked for lexical containment in the provided context.  A sentence passes if ≥ 25 % of its tokens appear in the context (configurable threshold).

Default support check: **normalized containment** — deterministic, zero-dep.
Upgrade path: pass a pluggable `support_fn(sentence, context) -> bool` — e.g. wrapping an NLI model.

#### NLI backend (optional — semantic faithfulness)

The default lexical backend cannot detect paraphrase, implication, or negation.  For production RAG pipelines, plug in the built-in NLI backend backed by a `cross-encoder/nli-deberta-v3-small` model:

```bash
pip install "llm-reliability-kit[nli]"
```

```python
from llm_reliability_kit.faithfulness import faithfulness_score
from llm_reliability_kit.nli import make_nli_support_fn, make_support_fn

# Option 1 — direct NLI factory
support_fn = make_nli_support_fn(threshold=0.5)
score = faithfulness_score(answer, context, support_fn=support_fn)

# Option 2 — unified backend factory
support_fn = make_support_fn("nli", threshold=0.5)
score = faithfulness_score(answer, context, support_fn=support_fn)

# Option 3 — custom model
support_fn = make_nli_support_fn(model="cross-encoder/nli-deberta-v3-xsmall", threshold=0.5)
```

The NLI model is loaded **lazily** — no import overhead unless you call these helpers.  If `sentence_transformers` is not installed, a clear `ImportError` is raised with the install command.

You can also use `make_support_fn("lexical", threshold=0.25)` to get the default lexical backend as an explicit object, so both backends share the same interface.

### Hallucination Risk Index (HRI)

Weighted combination of consistency risk and unfaithfulness.  Single deployable number you can threshold.

### White-box extension point

`ActivationProbe` in `hallucination.py` is a `Protocol` documenting the interface for a white-box detector that uses model activations — the approach implemented in the thesis.  No implementation is provided here; this is the extension point for future integration.

---

## Honest limitations

- **Lexical defaults are not semantic.** Token Jaccard and normalized containment cannot detect paraphrase, implication, or negation.  For production use, plug in sentence-transformers embeddings or an NLI model.
- **Consistency is necessary, not sufficient.** A model that consistently gives the wrong answer scores 1.0 for consistency.
- **No reference needed.** HRI is fully unsupervised, but calibrated threshold values are domain-specific.
- **HRI weights are priors, not calibrated.** The 0.5/0.5 split is reasonable but should be empirically tuned on domain-specific annotated data.

---

## Optional extras

```bash
pip install "llm-reliability-kit[llm]"          # openai — real model calls
pip install "llm-reliability-kit[nli]"          # sentence-transformers — NLI faithfulness backend
pip install "llm-reliability-kit[embeddings]"   # sentence-transformers — semantic similarity
pip install "llm-reliability-kit[tracing]"      # langfuse — observability
pip install "llm-reliability-kit[dev]"          # pytest, ruff — development
```

---

## Thesis reference

This library is the **black-box, deployable counterpart** to:

> **Hallucination Detection via Activation Probing** — M.Tech Thesis, Girisankar G
> [github.com/im-girisankar/hallucination-detection-probing](https://github.com/im-girisankar/hallucination-detection-probing)

The thesis probes internal model representations at inference time.  This library replicates the spirit of that work using only text inputs and outputs, enabling deployment without model internals access.

---

## License

MIT — Copyright (c) 2026 Girisankar G
