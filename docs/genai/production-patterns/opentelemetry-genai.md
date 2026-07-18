---
title: "OpenTelemetry for GenAI"
tags:
  - production-patterns
  - observability
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# OpenTelemetry for GenAI

## TL;DR

OpenTelemetry (OTel) is the industry standard for observability, and the GenAI semantic conventions extend it with GenAI-specific span attributes, metrics, and trace semantics. Instead of generic HTTP spans, a GenAI trace captures model parameters (temperature, top-p, max_tokens), token counts (prompt, completion, total), latency breakdowns (TTFT, generation time), and error modes (content filtering, rate limiting, hallucination detection). The architecture uses a three-span pattern: a **root GenAI span** for the full request, a **model call span** for the LLM interaction, and optional **tool execution spans** for each function call. Implement the OTel GenAI SDK or manual instrumentation, export to any OTel-compatible backend (Datadog, Grafana, Honeycomb), and you get dashboards for cost per user, latency percentiles, and error rates by model — without vendor lock-in.

**Interview key**: GenAI observability is about understanding cost-quality-latency trade-offs per model per user. OTel gives you the instrumentation layer that makes this possible without vendor lock-in. Know the three-span trace pattern and what each span captures.

???+ eli5 "🧸 Explain Like I'm 5"
    OpenTelemetry for GenAI is like a flight recorder for your AI app. It logs every step: when the request arrived (takeoff), what model was used (airline), how long it took to generate each token (flight time), what tools were called (layovers), and when the response finished (landing). If something goes wrong, you can replay the whole flight to find the problem. And since it's a standard format, any airport control tower (observability tool) can read the logs.

---

## Intuition — The Flight Recorder Analogy

Every commercial aircraft has a flight data recorder (black box) that logs hundreds of parameters: altitude, speed, engine temp, control surface positions. When something goes wrong, investigators replay the data to reconstruct exactly what happened.

GenAI applications need the same thing. Without observability, a user reports "the AI was slow" and you have no idea why. Was it model latency? Tool execution time? Network issues? Rate limiting?

OTel GenAI semantic conventions define the standard "black box" format for GenAI telemetry. Just as every aircraft logs the same parameters, every GenAI application logs the same observability data — model name, token counts, latency breakdown, tool calls, errors — in a format any OTel-compatible backend can ingest.

```mermaid
flowchart TB
    subgraph Trace["Complete GenAI Trace"]
        Root["Root Span<br/>gen_ai.request"]
        Model["Model Span<br/>gen_ai.model.call"]
        Tool1["Tool Span<br/>gen_ai.tool.call"]
        Tool2["Tool Span<br/>gen_ai.tool.call"]
    end

    subgraph Attributes["Semantic Attributes"]
        A1["gen_ai.request.model"]
        A2["gen_ai.request.temperature"]
        A3["gen_ai.response.usage.prompt_tokens"]
        A4["gen_ai.response.usage.completion_tokens"]
        A5["gen_ai.response.latency.ttft"]
    end

    Root --> Model
    Model --> Tool1
    Model --> Tool2

    Root -.- Attributes
    Model -.- Attributes

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### The Three-Span Trace Pattern

Every GenAI request produces a trace with three span types:

**1. Root Span (`gen_ai.request`):** Covers the full lifecycle — user request in, response out. Captures:
- Request parameters (model, temperature, max_tokens)
- Total latency (end-to-end)
- Final response metadata
- Error status (if the request failed)

**2. Model Call Span (`gen_ai.model.call`):** One per LLM invocation. Captures:
- Token counts (prompt, completion, total)
- Latency breakdown (TTFT, generation time per token)
- Model and provider info
- Content filter results

**3. Tool Execution Span (`gen_ai.tool.call`):** One per tool invocation. Captures:
- Tool name and arguments
- Execution duration
- Result metadata (success/failure, result size)

```mermaid
sequenceDiagram
    participant App as Application
    participant OTel as OTel SDK
    participant LLM as LLM Provider
    participant Tool as Tool Runtime

    App->>OTel: Start root span (gen_ai.request)
    OTel->>LLM: Start model span (gen_ai.model.call)
    LLM-->>OTel: Model response (tokens, latency)
    OTel-->>App: Token counts, timing

    Note over App,Tool: Tool calls (if any)
    App->>OTel: Start tool span (gen_ai.tool.call)
    OTel->>Tool: Execute tool
    Tool-->>OTel: Result
    OTel-->>App: Tool duration, result

    OTel->>App: Close root span
```

### Semantic Conventions (Key Attributes)

| Attribute | Type | Example | Span |
|---|---|---|---|
| `gen_ai.request.model` | string | `gpt-4o-mini` | root |
| `gen_ai.request.temperature` | double | `0.7` | root |
| `gen_ai.request.max_tokens` | int | `1024` | root |
| `gen_ai.request.top_p` | double | `0.9` | root |
| `gen_ai.response.usage.prompt_tokens` | int | `450` | model |
| `gen_ai.response.usage.completion_tokens` | int | `120` | model |
| `gen_ai.response.usage.total_tokens` | int | `570` | model |
| `gen_ai.response.latency.ttft` | double (ms) | `320.5` | model |
| `gen_ai.response.latency.per_token` | double (ms) | `42.1` | model |
| `gen_ai.response.model` | string | `gpt-4o-mini-2024-07-18` | model |
| `gen_ai.tool.name` | string | `search_documents` | tool |
| `gen_ai.tool.call_id` | string | `call_abc123` | tool |
| `gen_ai.tool.result_size` | int | `2048` | tool |
| `gen_ai.response.content_filter` | string | `NONE` / `WARNING` / `BLOCKED` | model |

### Metrics

Beyond traces, OTel GenAI defines metrics for aggregated observability:

| Metric | Type | Description |
|---|---|---|
| `gen_ai.request.duration` | Histogram | Request latency in ms |
| `gen_ai.request.token_usage` | Histogram | Total tokens per request |
| `gen_ai.request.prompt_tokens` | Histogram | Prompt tokens per request |
| `gen_ai.request.completion_tokens` | Histogram | Completion tokens per request |
| `gen_ai.request.cost` | Histogram | Estimated cost per request |
| `gen_ai.request.errors` | Counter | Error count by error type |
| `gen_ai.server.requests` | Counter | Total request count |

---

## Key Equations

**Cost estimation from token counts:**

$$C = P_{tokens} \times R_{prompt} + C_{tokens} \times R_{completion}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Total cost C is a two-line bill: one charge for reading (prompt tokens × prompt rate) and
    one for writing (completion tokens × completion rate). Most providers charge completion tokens
    at 3–5× the prompt rate because generating a token requires a full forward pass through the
    model, while reading prompt tokens uses the more efficient prefill phase. Tracking both counts
    in telemetry lets you attribute cost to specific prompts (a long system prompt versus a long
    conversation history) and optimize the right thing — often cutting prompt tokens via caching
    or cutting output tokens by asking for shorter responses.

Read this as: the cost of a GenAI request is the prompt token count times the prompt rate plus the completion token count times the completion rate. Most providers charge different rates for input and output tokens.

| Symbol | Meaning |
|---|---|
| $C$ | Total cost of the request |
| $P_{tokens}$ | Number of prompt (input) tokens |
| $R_{prompt}$ | Cost per prompt token |
| $C_{tokens}$ | Number of completion (output) tokens |
| $R_{completion}$ | Cost per completion token |

**Mini-example:** 450 prompt tokens at $3/M tokens + 120 completion tokens at $15/M tokens = 450 × 0.000003 + 120 × 0.000015 = $0.00135 + $0.00180 = $0.00315 per request.

**Latency percentile calculation:**

$$P_{95} = \text{value at position } \lceil 0.95 \times n \rceil \text{ in sorted latency array}$$


Read this as: sort all request latencies, take the value at the 95th percentile position. This tells you the latency that 95% of requests fall under — the "worst typical case."

| Symbol | Meaning |
|---|---|
| $P_{95}$ | 95th percentile latency |
| $n$ | Total number of requests in the window |

**Error rate by error type:**

$$E_{type} = \frac{N_{type}}{N_{total}} \times 100$$


Read this as: error rate for a specific error type (rate limit, content filter, timeout) is the count of that error divided by total requests.

???+ eli5 "🧸 Explain Like I'm 5"
    Cost calculation is like a restaurant bill: appetizers (prompt tokens) cost less than main courses (completion tokens). You multiply how many of each you ordered by their price, then add them up. Latency percentiles are like sorting students by test scores — the 95th percentile means "95 out of 100 students finished in this time or faster." It tells you about the slow cases, not just the average.

---

## Code Implementation

### OTel GenAI Instrumentation (OpenAI)

```python
import time
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.semconv.genai import (
    GenAIRequestAttributes,
    GenAIResponseAttributes,
)
from openai import OpenAI

# Setup tracer
provider = TracerProvider()
provider.add_span_processor(
    SimpleSpanProcessor(ConsoleSpanExporter())
)
tracer = trace.get_tracer(__name__)
trace.set_tracer_provider(provider)


class InstrumentedOpenAI:
    """OpenAI wrapper with OTel GenAI instrumentation."""

    def __init__(self, model: str = "gpt-4o-mini"):
        self.client = OpenAI()
        self.model = model

    def chat_completion(self, messages: list[dict], **kwargs):
        start_time = time.monotonic()

        with tracer.start_as_current_span("gen_ai.request") as root:
            root.set_attribute(
                GenAIRequestAttributes.MODEL, self.model
            )
            root.set_attribute(
                GenAIRequestAttributes.TEMPERATURE,
                kwargs.get("temperature", 1.0),
            )
            root.set_attribute(
                GenAIRequestAttributes.MAX_TOKENS,
                kwargs.get("max_tokens", 1024),
            )

            with tracer.start_as_current_span(
                "gen_ai.model.call"
            ) as model_span:
                model_span.set_attribute(
                    GenAIRequestAttributes.MODEL, self.model
                )

                ttft_start = time.monotonic()
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **kwargs,
                )
                ttft = (time.monotonic() - ttft_start) * 1000

                usage = response.usage
                model_span.set_attribute(
                    GenAIResponseAttributes.PROMPT_TOKENS,
                    usage.prompt_tokens,
                )
                model_span.set_attribute(
                    GenAIResponseAttributes.COMPLETION_TOKENS,
                    usage.completion_tokens,
                )
                model_span.set_attribute(
                    GenAIResponseAttributes.TOTAL_TOKENS,
                    usage.total_tokens,
                )
                model_span.set_attribute(
                    "gen_ai.response.latency.ttft", ttft
                )

                per_token = (
                    (time.monotonic() - start_time) * 1000
                ) / usage.completion_tokens if usage.completion_tokens else 0
                model_span.set_attribute(
                    "gen_ai.response.latency.per_token",
                    per_token,
                )

            total_latency = (
                time.monotonic() - start_time
            ) * 1000
            root.set_attribute(
                "gen_ai.response.latency.total", total_latency
            )

            return response


# Usage
client = InstrumentedOpenAI(model="gpt-4o-mini")
response = client.chat_completion(
    messages=[{"role": "user", "content": "Explain OTel"}],
    temperature=0.7,
    max_tokens=500,
)
print(f"Response: {response.choices[0].message.content}")
```

### Tool Call Instrumentation

```python
import time
from opentelemetry import trace

tracer = trace.get_tracer(__name__)


class InstrumentedToolExecutor:
    """Tool executor with OTel span for each invocation."""

    def __init__(self):
        self.tools: dict[str, callable] = {}

    def register(self, name: str, func: callable, description: str):
        self.tools[name] = func

    def execute(self, name: str, arguments: dict) -> dict:
        with tracer.start_as_current_span(
            "gen_ai.tool.call"
        ) as span:
            span.set_attribute("gen_ai.tool.name", name)
            span.set_attribute(
                "gen_ai.tool.arguments",
                str(arguments),
            )

            start = time.monotonic()
            try:
                result = self.tools[name](**arguments)
                duration = (time.monotonic() - start) * 1000

                span.set_attribute(
                    "gen_ai.tool.duration_ms", duration
                )
                span.set_attribute(
                    "gen_ai.tool.result_size",
                    len(str(result)),
                )
                span.set_attribute(
                    "gen_ai.tool.success", True
                )

                return {"status": "ok", "data": result}

            except Exception as e:
                duration = (time.monotonic() - start) * 1000
                span.set_attribute(
                    "gen_ai.tool.duration_ms", duration
                )
                span.set_attribute(
                    "gen_ai.tool.success", False
                )
                span.set_attribute(
                    "gen_ai.tool.error", str(e)
                )
                span.record_exception(e)

                return {
                    "status": "error",
                    "error": str(e),
                }


executor = InstrumentedToolExecutor()
executor.register(
    "search_documents",
    lambda q: f"Results for: {q}",
    "Search by keyword",
)

result = executor.execute(
    "search_documents", {"q": "deployment runbook"}
)
print(result)
```

### Metrics Export

```python
from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    PeriodicExportingMetricReader,
    ConsoleMetricExporter,
)

# Setup metrics
reader = PeriodicExportingMetricReader(
    ConsoleMetricExporter()
)
provider = MeterProvider(metric_readers=[reader])
metrics.set_meter_provider(provider)
meter = metrics.get_meter(__name__)

# Define metrics
request_duration = meter.create_histogram(
    name="gen_ai.request.duration",
    unit="ms",
    description="Request latency in milliseconds",
)

token_usage = meter.create_histogram(
    name="gen_ai.request.token_usage",
    unit="tokens",
    description="Total tokens per request",
)

error_counter = meter.create_counter(
    name="gen_ai.request.errors",
    description="Count of requests by error type",
)


def record_metrics(
    duration_ms: float,
    total_tokens: int,
    error_type: str | None = None,
):
    request_duration.record(duration_ms)
    token_usage.record(total_tokens)

    if error_type:
        error_counter.add(
            1, {"gen_ai.error.type": error_type}
        )


# Usage
record_metrics(
    duration_ms=1240.5,
    total_tokens=570,
    error_type=None,
)
print("Metrics recorded")
```

---

## Interview Angle

**Q1: What are the three spans in a GenAI trace and what does each capture?**

A: The root span (`gen_ai.request`) covers the full request lifecycle — model, parameters, total latency, and final status. The model call span (`gen_ai.model.call`) captures the LLM interaction — token counts, TTFT, per-token latency, content filter results. Tool execution spans (`gen_ai.tool.call`) capture each function call — tool name, arguments, duration, result size, and success/failure status.

**Q2: Why is OTel better than vendor-specific observability for GenAI?**

A: OTel is vendor-agnostic — you can switch between Datadog, Grafana, Honeycomb, or any OTel-compatible backend without changing instrumentation. Vendor-specific solutions (LangSmith, Weights & Biases) lock you into their ecosystem. OTel also gives you the flexibility to add custom attributes and metrics that vendor solutions may not support.

**Q3: What metrics matter most for GenAI cost optimization?**

A: Token counts per request (prompt vs. completion), cost per request (derived from token counts × provider rates), cost per user (aggregate cost by user ID), and cost by model (compare gpt-4o-mini vs. gpt-4o costs). Track these as histograms to understand distribution, not just averages — the 95th percentile of cost is more informative than the mean.

**Q4: How do you measure TTFT and why does it matter?**

A: TTFT (time to first token) is the time from request submission to the first token of the response. Measure it by timing the initial API call to the first chunk in a streaming response. TTFT matters because it's the user's perceived latency — a 2-second TTFT feels slow even if the full generation is fast. High TTFT often indicates provider contention, prompt preprocessing, or network issues.

**Q5: How do you handle PII in GenAI traces?**

A: By default, messages and responses contain user data. Configure OTel's attribute filtering to redact sensitive fields — strip message content, keep only metadata (token counts, model, latency). Some backends support span-level sampling: store full traces for a sample of requests (1-10%) and metadata-only for the rest.

**Q6: How do you trace multi-step agent systems?**

A: Each agent step gets its own root span, nested under a top-level session span. Tool calls within each step get child spans. Use `trace_id` propagation to link spans across agent iterations. The full trace shows: session → step 1 (model call, tool calls) → step 2 (model call, tool calls) → final response.

**Q7: What's the observability difference between streaming and non-streaming LLM calls?**

A: Streaming adds complexity — you need to capture latency milestones (TTFT, per-chunk timing) in addition to total duration. Non-streaming gives you all data at once (simple). For streaming, instrument the chunk iterator: record TTFT on the first chunk, per-token latency on each subsequent chunk, and aggregate token counts when the stream completes.

---

## Common Mistakes

- **Only tracking averages**: Average latency hides slow requests. Track p50, p95, and p99 to understand the full distribution. A 500ms average with a 5s p99 is a problem the average hides.
- **No cost attribution**: Tracking token counts without cost calculations means you can't answer "how much did this feature cost?" Derive cost from token counts × provider rate card.
- **Not distinguishing prompt vs. completion tokens**: Prompt and completion tokens have different costs and different optimization strategies. Caching reduces prompt tokens; shorter responses reduce completion tokens. Track them separately.
- **Missing tool execution traces**: If the agent calls tools but you only trace the model call, you're blind to where the time goes. Tool execution often dominates total latency.
- **No error type classification**: "Error" as a generic category doesn't help. Classify errors as rate limit, content filter, timeout, invalid argument, and server error — each has a different root cause and fix.
- **Over-collection of PII**: Storing full prompt and response content in traces creates a data privacy liability. Redact or sample content; keep structural data (timing, tokens, model) at full fidelity.
- **Ignoring OTel sampling configuration**: At production scale, tracing every request is expensive and unnecessary. Use head-based sampling (trace every Nth request consistently) or tail-based sampling (retain traces with errors or high latency).

---

## Connections

- **[LLM Observability](llm-observability.md)**: The companion overview page. OTel is the implementation layer for the observability concepts covered there — traces, metrics, and dashboards.
- **[LLM Routing](llm-routing.md)**: OTel metrics (cost, latency, error rate per model) are the inputs to routing decisions. A router uses observability data to choose the optimal model for each request.
- **[FinOps for LLMs](finops-llms.md)**: Cost tracking via OTel metrics feeds FinOps dashboards. Token-based cost attribution is the foundation of LLM cost management.
- **[SRE for AI](sre-for-ai.md)**: OTel observability is the foundation of SRE for GenAI — SLIs, SLOs, and error budgets all derive from instrumented telemetry.
- **[AI Gateways](ai-gateways.md)**: Gateways can add OTel instrumentation at the proxy layer, providing observability without modifying application code.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the three span types in the OTel GenAI trace pattern?", "options": ["Input span, processing span, output span", "Root span (gen_ai.request), model call span (gen_ai.model.call), tool execution span (gen_ai.tool.call)", "HTTP span, database span, cache span", "Prompt span, response span, error span"], "correct": 1, "explanation": "The three-span pattern consists of: a root span covering the full request lifecycle, a model call span for each LLM interaction (capturing token counts and latency), and tool execution spans for each function call the model makes. This structure provides complete visibility into every component of a GenAI request."}, {"question": "Why is tracking prompt tokens separately from completion tokens important?", "options": ["They are the same — no need to separate them", "Prompt and completion tokens have different costs and different optimization strategies (caching for prompts, shorter responses for completions)", "Completion tokens are always more important", "Only prompt tokens affect latency"], "correct": 1, "explanation": "Prompt tokens cost less per token than completion tokens at most providers. Optimization strategies also differ: prompt caching reduces prompt token counts, while response formatting and max_tokens constraints reduce completion tokens. Tracking them separately enables targeted optimization."}, {"question": "What does TTFT measure and why is it important for user experience?", "options": ["Total tokens from the full trace", "Time to first token — the delay from request submission to the first response token, which determines perceived latency", "Training time for the fine-tuning task", "Time the tool took to execute"], "correct": 1, "explanation": "TTFT (time to first token) measures the delay from request submission to receiving the first token of the response. It determines the user&#39;s perceived latency — a 2-second TTFT feels slow even if the full generation is fast. High TTFT often indicates provider contention or network issues."}, {"question": "How should you handle PII in GenAI OTel traces?", "options": ["Store everything — PII is fine in observability data", "Configure attribute filtering to redact sensitive fields, or sample content at low rates while keeping structural data at full fidelity", "PII handling is not the concern of observability", "Only store PII for error traces"], "correct": 1, "explanation": "By default, messages and responses contain user data. Configure OTel attribute filtering to strip message content while retaining metadata (token counts, model, latency). Use tail-based sampling: retain full traces only for a sample of requests (1-10%) or for traces with errors, and metadata-only for the rest."}, {"question": "What is the risk of only tracking average latency for GenAI requests?", "options": ["Average latency is always sufficient", "Average latency hides slow requests — a 500ms average with a 5s p99 is a serious problem that the average doesn&#39;t reveal", "Average latency overestimates performance", "Average latency is more reliable than percentiles"], "correct": 1, "explanation": "Average latency masks the tail. A request stream with p50=200ms and p99=5s has a reasonable average but terrible worst-case experience. Always track p50, p95, and p99 to understand the full latency distribution. The tail (p95/p99) is what users actually experience as slow."}]'></div>

