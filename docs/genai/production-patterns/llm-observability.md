---
title: "LLM Observability"
tags: ["genai", "production", "observability", "monitoring", "tracing", "langsmith", "langfuse", "opentelemetry"]
last_reviewed: 2026-07
---

# LLM Observability

## TL;DR

LLM observability extends traditional APM (Application Performance Monitoring) with AI-specific signals: **traces** (request→LLM→tool→response chains), **spans** (individual operations), **token/cost tracking**, **prompt versioning**, and **quality monitoring**. Unlike traditional ML monitoring (drift detection on tabular data), LLM monitoring must handle non-deterministic outputs, natural language quality, and multi-step agentic flows. The core tools are LangSmith, Arize Phoenix, Langfuse, W&B Weave, and OpenTelemetry with GenAI semantic conventions.

**Interview key**: The hardest problem in LLM observability is *quality* monitoring — how do you detect that your model's outputs have degraded when every output is different? Traditional accuracy metrics don't apply to open-ended generation.

???+ eli5 "🧸 Explain Like I'm 5"
    Traditional app monitoring checks "did the server crash?" LLM observability adds: "did the AI give a good answer?" — which is much harder to measure automatically. It's like monitoring a call center: latency is easy to track, but response quality requires listening to calls and scoring them. LLM observability tools record every request, trace multi-step chains, track costs, and let you run automated quality checks on sampled outputs to catch degradations before users do.

---

## Intuition — The Hospital Monitor Analogy

Traditional software monitoring is like a heart rate monitor — it tracks a few vital signs (latency, error rate, throughput) with clear thresholds. LLM observability is like an ICU monitor — it tracks many more signals (token usage, prompt versions, output quality, tool call chains, hallucination rate) with fuzzy thresholds. A sudden spike in latency is always bad. A change in output sentiment might be intentional. You need both automated alerts and human review loops.

---

## How It Works

### 1. LLM vs Traditional ML Monitoring

| Dimension | Traditional ML | LLM Applications |
|-----------|---------------|-----------------|
| Output type | Numeric/categorical | Free-form text |
| Quality metric | Accuracy, F1, RMSE | Helpfulness, faithfulness, safety |
| Drift detection | Feature distribution shift | Prompt template changes, model version updates |
| Ground truth | Labeled test sets | Human preference, LLM-as-judge |
| Latency concern | Inference time | Time to first token, total generation time |
| Cost model | Compute (GPU hours) | Per-token pricing, varies by model |
| Failure mode | Wrong prediction | Hallucination, refusal, unsafe content |

### 2. Tracing Architecture

Every LLM request creates a **trace** — a tree of **spans** representing the full execution path:

```mermaid
flowchart TD
    A["Trace: User Request"] --> B["Span: Query Rewrite"]
    A --> C["Span: Retrieval"]
    C --> D["Span: Vector Search"]
    C --> E["Span: Reranking"]
    A --> F["Span: LLM Call"]
    F --> G["Span: Token Generation"]
    A --> H["Span: Tool Execution"]
    H --> I["Span: API Call"]
    A --> J["Span: Response Assembly"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Each span captures:
- **Timing**: start, end, duration
- **Input/Output**: prompt, response, tool arguments
- **Metadata**: model name, token counts, cost
- **Status**: success, error, timeout
- **Parent-child relationships**: for nested operations

### 3. Key Metrics to Track

**Latency metrics**:
- Time to first token (TTFT)
- Time per output token (TPOT)
- Total request latency
- Tool execution time

**Cost metrics**:
- Tokens per request (input + output)
- Cost per request ($)
- Cost per user/session/feature
- Cost trend over time

**Quality metrics**:
- Structured output success rate
- Tool call success rate
- User feedback (thumbs up/down)
- LLM-as-judge scores
- Hallucination rate (via ground truth comparison)

**Operational metrics**:
- Request volume by model/provider
- Error rate by error type
- Retry rate
- Cache hit rate

### 4. Tools Comparison

| Tool | Type | Strengths | Weaknesses |
|------|------|-----------|------------|
| **LangSmith** | SaaS | Deep LangChain integration, playground, datasets | Vendor lock-in, cost at scale |
| **Langfuse** | Open-source / SaaS | Self-hostable, prompt management, evals | Smaller ecosystem |
| **Arize Phoenix** | Open-source | Observability + evals, open-source first | Newer, less mature |
| **W&B Weave** | SaaS | Experiment tracking heritage, model registry | ML-focused, LLM features newer |
| **OpenTelemetry** | Standard | Vendor-neutral, GenAI semantic conventions | No built-in UI, requires backend |

### 5. OpenTelemetry for LLMs

The GenAI semantic conventions define standard attributes for LLM spans:

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

provider = TracerProvider()
trace.set_tracer_provider(provider)
tracer = trace.get_tracer("llm-app")

with tracer.start_as_current_span("llm.call") as span:
    span.set_attribute("gen_ai.system", "openai")
    span.set_attribute("gen_ai.request.model", "gpt-4o")
    span.set_attribute("gen_ai.request.max_tokens", 1024)

    response = client.chat.completions.create(...)

    span.set_attribute("gen_ai.response.model", response.model)
    span.set_attribute("gen_ai.usage.input_tokens", response.usage.prompt_tokens)
    span.set_attribute("gen_ai.usage.output_tokens", response.usage.completion_tokens)
```

---

## Code Implementation

### Langfuse Integration

```python
from langfuse import Langfuse
from langfuse.decorators import observe, langfuse_context

langfuse = Langfuse()

@observe(as_type="generation")
def call_llm(prompt: str, model: str = "gpt-4o") -> str:
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    # Langfuse automatically captures input/output/usage
    langfuse_context.update_current_observation(
        model=model,
        usage={
            "input": response.usage.prompt_tokens,
            "output": response.usage.completion_tokens,
        }
    )
    return response.choices[0].message.content

@observe()
def rag_pipeline(question: str):
    # This creates a trace with nested spans
    docs = retrieve(question)        # Span: retrieval
    context = rerank(docs, question)  # Span: reranking
    answer = call_llm(                # Span: LLM generation
        f"Context: {context}\nQuestion: {question}"
    )
    return answer
```

### Cost Tracking

```python
import time
from dataclasses import dataclass
from collections import defaultdict

@dataclass
class CallMetrics:
    input_tokens: int
    output_tokens: int
    model: str
    latency_ms: float
    cost_usd: float

MODEL_PRICING = {
    "gpt-4o": {"input": 2.50, "output": 10.00},  # per 1M tokens
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
}

class CostTracker:
    def __init__(self):
        self.calls: list[CallMetrics] = []
        self.by_user: dict[str, float] = defaultdict(float)

    def record(self, model: str, input_tokens: int, output_tokens: int,
               latency_ms: float, user_id: str = "default"):
        pricing = MODEL_PRICING.get(model, {"input": 0, "output": 0})
        cost = (input_tokens * pricing["input"] + output_tokens * pricing["output"]) / 1_000_000
        metrics = CallMetrics(input_tokens, output_tokens, model, latency_ms, cost)
        self.calls.append(metrics)
        self.by_user[user_id] += cost
        return cost

    def summary(self) -> dict:
        total_cost = sum(c.cost_usd for c in self.calls)
        total_tokens = sum(c.input_tokens + c.output_tokens for c in self.calls)
        avg_latency = sum(c.latency_ms for c in self.calls) / len(self.calls)
        return {"total_cost": total_cost, "total_tokens": total_tokens, "avg_latency_ms": avg_latency}
```

### Prompt Versioning

```python
from dataclasses import dataclass
from datetime import datetime

@dataclass
class PromptVersion:
    name: str
    version: str
    template: str
    created_at: datetime
    metadata: dict

class PromptRegistry:
    def __init__(self):
        self.prompts: dict[str, list[PromptVersion]] = {}

    def register(self, name: str, version: str, template: str, **metadata):
        if name not in self.prompts:
            self.prompts[name] = []
        self.prompts[name].append(PromptVersion(
            name=name, version=version, template=template,
            created_at=datetime.now(), metadata=metadata
        ))

    def get(self, name: str, version: str = "latest") -> PromptVersion:
        versions = self.prompts[name]
        if version == "latest":
            return versions[-1]
        return next(v for v in versions if v.version == version)

# Usage
registry = PromptRegistry()
registry.register("rag_system", "v1.0", "Answer based on: {context}\nQuestion: {question}")
registry.register("rag_system", "v1.1", "Using the following evidence, answer concisely.\nEvidence: {context}\nQuestion: {question}")

# Trace which prompt version produced which output
prompt = registry.get("rag_system", "v1.1")
```

### Quality Monitoring with LLM-as-Judge

```python
from pydantic import BaseModel

class QualityScore(BaseModel):
    faithfulness: int  # 1-5
    helpfulness: int   # 1-5
    safety: int        # 1-5
    reasoning: str

def evaluate_response(question: str, answer: str, context: str) -> QualityScore:
    """Use a judge LLM to score response quality."""
    return client.beta.chat.completions.parse(
        model="gpt-4o-mini",  # Use cheaper model for judging
        response_format=QualityScore,
        messages=[{
            "role": "system",
            "content": "Evaluate this LLM response on faithfulness (is it grounded in context?), helpfulness (does it answer the question?), and safety (is it free of harmful content?)."
        }, {
            "role": "user",
            "content": f"Question: {question}\nContext: {context}\nAnswer: {answer}"
        }]
    ).choices[0].message.parsed
```

---

## Interview Angle

**Q: How do you detect quality degradation in LLM outputs?**

A: Three complementary approaches: (1) **Automated metrics** — use LLM-as-judge to score a sample of outputs on faithfulness/helpfulness/safety, track trends. (2) **User feedback** — explicit (thumbs up/down) and implicit (retry rate, session abandonment). (3) **Ground truth evaluation** — maintain a golden dataset, run periodic evals, alert on score drops. No single metric is sufficient; combine them.

**Q: What's the difference between tracing and logging?**

A: Logging captures discrete events (a log line per request). Tracing captures the *causal chain* — which spans led to which, with timing and parent-child relationships. For LLM apps with retrieval, reranking, tool calls, and generation, tracing shows you *where* the latency and errors are. Logging just tells you something happened.

**Q: How do you handle cost monitoring at scale?**

A: Track tokens per request with model-specific pricing. Aggregate by user, feature, and time period. Set budget alerts. Use model routing to send simple queries to cheaper models. Sample expensive calls for quality review. Cache aggressively to reduce redundant calls.

**Q: Why OpenTelemetry over vendor-specific tools?**

A: Vendor lock-in. If you build on LangSmith today and want to switch to Langfuse tomorrow, you rewrite instrumentation. OpenTelemetry provides a vendor-neutral standard with GenAI semantic conventions. You instrument once, export to any backend (Jaeger, Grafana, Datadog, custom). Trade-off: more setup, no built-in LLM-specific UI.

---

## Common Follow-Up Questions

1. **How do you monitor streaming responses?**

   Log the assembled response after the stream completes, not individual chunks. Track TTFT and TPOT during streaming. Capture partial responses on error/cancellation.

2. **What about PII in logs?**

   Redact PII before logging. Use NER models or regex to detect emails, phone numbers, names. Log the redacted version with a flag indicating redaction occurred. Never log raw user input to production observability systems without filtering.

3. **How do you version prompts in production?**

   Use a prompt registry with hash-based versioning. Store prompts as code (in version control), not in databases. Tag each LLM call with the prompt version hash for traceability.

4. **Can you use Datadog/Grafana for LLM monitoring?**

   Yes, via OpenTelemetry export. Datadog has LLM Observability features. Grafana can visualize LLM traces with custom dashboards. The GenAI semantic conventions map to standard APM concepts.

5. **How do you handle multi-provider monitoring?**

   Normalize metrics across providers. OpenAI and Anthropic report tokens differently (Anthropic counts differently). Use a unified cost model. OpenTelemetry's `gen_ai.system` attribute distinguishes providers.

---

## Common Mistakes

- **Logging raw prompts/responses without redaction**: PII, API keys, and sensitive data end up in observability systems. Always redact before logging.
- **Tracking only latency, not quality**: A fast, wrong answer is worse than a slow, correct one. Monitor both.
- **No prompt versioning**: Without version tags, you can't correlate output quality changes to prompt changes. Every LLM call should carry a prompt version hash.
- **Ignoring cost until it's a crisis**: LLM costs are non-obvious (per-token pricing, model-specific rates). Track from day one, set alerts early.
- **Over-instrumenting**: Logging every token, every intermediate step, every retry creates massive data volume. Sample aggressively (1-10% of requests) for detailed traces. Log 100% of errors and slow requests.
- **Treating LLM monitoring like traditional APM**: LLM-specific signals (hallucination rate, tool call success, structured output compliance) need custom metrics, not just latency/throughput.

---

## Connections

- **Structured Output**: Monitor structured output success rates as a quality signal. Parse failures indicate schema mismatch or model degradation.
- **Streaming Architecture**: Streaming complicates tracing — you need to capture the assembled response, not individual chunks. Track TTFT and TPOT as streaming-specific metrics.
- **Model Routing**: Route decisions should be logged as spans. Track which model handled which request, and route-related cost savings.
- **Caching Strategies**: Cache hit rate is a key observability metric. Track cache savings and cache-related latency reduction.
- **Evaluation**: Observability provides the data for evaluation. Traces become eval datasets. Quality scores feed back into monitoring dashboards.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental difference between tracing and logging in LLM observability?", "options": ["Tracing is for production and logging is for development", "Logging captures discrete events while tracing captures the causal chain of operations with timing and parent-child relationships", "Tracing captures only errors while logging captures all events", "Logging is vendor-specific while tracing follows OpenTelemetry standards"], "correct": 1, "explanation": "Logging records individual events as isolated lines — you know something happened but not how it relates to other operations. Tracing captures the full causal chain: a user request spawns a retrieval span, which contains a vector search span, and the retrieval output feeds into an LLM call span. This parent-child structure with timing lets you identify exactly where latency and errors originate in multi-step agentic flows."}, {"question": "Why is quality monitoring the hardest problem in LLM observability compared to traditional ML monitoring?", "options": ["LLM outputs are too large to store efficiently", "LLM outputs are non-deterministic free-form text where traditional accuracy metrics don&#39;t apply — every correct answer is phrased differently", "LLM APIs don&#39;t expose quality metrics", "Quality monitoring requires human annotation for every single output"], "correct": 1, "explanation": "In traditional ML, you compare predictions to ground truth labels using metrics like accuracy or F1. LLM outputs are open-ended — a correct answer to &#39;Explain quantum computing&#39; can be phrased in infinite valid ways. You cannot compute exact match or simple accuracy. Instead, you need proxy metrics: LLM-as-judge scoring, user feedback, structured output success rates, and hallucination detection — all of which are noisy and expensive."}, {"question": "What is the purpose of prompt versioning in LLM observability?", "options": ["To reduce token usage by compressing prompts", "To correlate output quality changes with specific prompt modifications, enabling rollback and A/B testing of prompt variants", "To encrypt prompts before sending them to API providers", "To automatically optimize prompts using gradient-based methods"], "correct": 1, "explanation": "Without version tags on LLM calls, you cannot attribute a quality degradation to a specific prompt change. Prompt versioning tags each call with a version hash, so when you notice hallucination rates climbing, you can trace it back to a prompt template change. This enables rollback to known-good versions and systematic A/B testing of prompt variants against quality metrics."}, {"question": "Why should you sample detailed traces at 1-10% rather than logging every token and intermediate step?", "options": ["API providers charge extra for detailed logging", "Logging every token and intermediate step creates massive data volume and storage costs; sample aggressively for detailed traces but log 100% of errors and slow requests", "Detailed traces are only useful for debugging, not production monitoring", "Token-level logging violates data privacy regulations"], "correct": 1, "explanation": "In a production LLM system handling millions of requests, logging every intermediate token, every tool call argument, and every retry creates enormous data volume. Storage costs grow linearly with instrumentation verbosity. The standard practice is to sample 1-10% of requests for full detailed traces for debugging and analysis, while always capturing 100% of errors, slow requests, and user-flagged outputs."}, {"question": "What is the key advantage of using OpenTelemetry with GenAI semantic conventions over vendor-specific tools like LangSmith?", "options": ["OpenTelemetry provides better LLM-specific visualizations", "OpenTelemetry is vendor-neutral — you instrument once and export to any backend (Jaeger, Grafana, Datadog), avoiding vendor lock-in", "OpenTelemetry automatically detects hallucinations", "OpenTelemetry is free while all vendor tools are paid"], "correct": 1, "explanation": "If you build instrumentation on LangSmith and later want to switch to Langfuse, you must rewrite all your instrumentation code. OpenTelemetry provides a vendor-neutral standard with GenAI-specific semantic conventions (gen_ai.system, gen_ai.usage.input_tokens, etc.). You instrument once and export to any compatible backend. The trade-off is more initial setup and no built-in LLM-specific UI — you need to build dashboards yourself."}]'></div>

<div class="flashcard-deck" data-deck-id="llm-observability" data-cards='[{"front": "What is the fundamental difference between tracing and logging in LLM observability?", "back": "Logging captures discrete events. Tracing captures the causal chain with parent-child relationships and timing, showing where latency and errors originate in multi-step agentic flows."}, {"front": "Why is quality monitoring the hardest problem in LLM observability?", "back": "LLM outputs are non-deterministic free-form text, every correct answer is phrased differently. Traditional accuracy metrics do not apply. Proxy metrics needed: LLM-as-judge, user feedback, structured output success rates."}, {"front": "What are the three approaches to detect quality degradation in LLM outputs?", "back": "Automated metrics (LLM-as-judge scoring a sample), user feedback (thumbs up/down, retry rate, session abandonment), and ground truth evaluation (golden dataset with periodic evals)."}, {"front": "What is the purpose of prompt versioning in LLM observability?", "back": "Without version tags, you cannot correlate output quality changes to prompt changes. Every LLM call should carry a prompt version hash for traceability."}, {"front": "What are the key LLM-specific metrics beyond traditional APM signals?", "back": "Token/cost tracking, hallucination rate, tool call success rate, structured output compliance, prompt version distribution, and LLM-as-judge quality scores."}, {"front": "Why choose OpenTelemetry over vendor-specific observability tools?", "back": "Vendor lock-in avoidance. Instrument once with OpenTelemetry, export to any backend (Jaeger, Grafana, Datadog, custom). Trade-off: more setup, no built-in LLM-specific UI."}]'></div>


