---
title: LLMOps Platforms
tags:
  - genai
  - ai-engineering
  - llmops
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# LLMOps Platforms

## TL;DR

Start with structured JSON logs and git before reaching for an LLMOps platform. The landscape spans five categories — tracing & observability, evaluation, prompt management, gateway/router, and fine-tuning platforms — but most teams adopt too early. Buy when you need distributed tracing or team collaboration; build when you're still figuring out your stack. The metrics that matter: eval pass rate, P50/P95 latency, cost per query, and error rate.

???+ eli5 "🧸 Explain Like I'm 5"
    LLMOps platforms are the toolbox for running AI apps in production: they log every request, score output quality, version your prompts, and alert you when things degrade. Think of them as the DevOps tools (logging, monitoring, deployment) but designed for the weird properties of language models — responses are non-deterministic, quality is subjective, and costs can spike without warning. Start simple (logs + git), add platforms only when your team needs them.

---

## Intuition

LLMOps is DevOps for LLM applications. Just as DevOps tools help you deploy, monitor, and iterate on software, LLMOps tools help you manage prompts, trace LLM calls, evaluate quality, and optimize costs. The question isn't whether you need observability — it's how much infrastructure to build vs buy.

---

## How It Works

### Platform Categories

```mermaid
graph TD
    A[LLMOps Stack] --> B[Tracing & Observability]
    A --> C[Evaluation Platforms]
    A --> D[Prompt Management]
    A --> E[Gateway / Router]
    A --> F[Fine-tuning Platforms]

    B --> B1[Distributed tracing]
    B --> B2[Cost attribution]
    B --> B3[Latency breakdown]

    C --> C1[Eval pipelines]
    C --> C2[Dataset management]
    C --> C3[Experiment comparison]

    D --> D1[Version control]
    D --> D2[A/B testing]
    D --> D3[Registry]

    E --> E1[Load balancing]
    E --> E2[Fallback chains]
    E --> E3[Caching]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Tracing & Observability

Distributed tracing for LLM calls follows the full request path:

```python
class LLMTracer:
    """Trace LLM call chains for debugging and optimization."""

    def __init__(self):
        self.traces: list[dict] = []

    def start_trace(self, trace_id: str, user_query: str):
        self.current_trace = {
            "trace_id": trace_id,
            "query": user_query,
            "steps": [],
            "start_time": time.time(),
        }

    def add_step(self, step_type: str, input: str,
                 output: str, metadata: dict):
        self.current_trace["steps"].append({
            "type": step_type,
            "input": input,
            "output": output,
            "latency_ms": metadata.get("latency_ms", 0),
            "tokens": metadata.get("tokens", 0),
            "cost": metadata.get("cost", 0),
        })

    def end_trace(self, final_output: str):
        self.current_trace["output"] = final_output
        self.current_trace["total_latency_ms"] = (
            (time.time() - self.current_trace["start_time"]) * 1000
        )
        self.traces.append(self.current_trace)
```

### Build vs Buy Decision

| Approach | When to Use | Pros | Cons |
|---|---|---|---|
| Structured logging + git | Early stage, small team | Simple, no vendor lock-in | Manual analysis, no distributed tracing |
| Open-source (Langfuse, Phoenix) | Growing team, budget-conscious | Free, customizable | Self-hosted, maintenance burden |
| Commercial platform (LangSmith, Braintrust) | Production, team collaboration | Managed, feature-rich | Cost, vendor lock-in |

### Key Production Metrics

**Quality metrics:**
- Eval pass rate (automated scoring)
- User satisfaction (thumbs up/down)
- Task completion rate

**Performance metrics:**
- P50/P95/P99 latency
- Time-to-first-token (TTFT)
- Throughput (requests/second)

**Cost metrics:**
- Cost per query
- Cost per successful task
- Cost attribution by feature

**Reliability metrics:**
- Error rate
- Timeout rate
- Provider availability

---

## Interview Angle

**Common question phrasings:**

- "Design the observability stack for an AI product with 1M daily queries"
- "How do you debug a quality regression in production?"
- "What metrics would you put on a dashboard for an AI feature?"
- "Build vs buy for LLM observability — how do you decide?"

---

## Connections

- **[AI Engineering Overview](index.md)**: Parent section
- **[Production Monitoring](production-monitoring-observability.md)**: Monitoring specifics
- **[LLM Observability](../production-patterns/llm-observability.md)**: Observability patterns
- **[Prompt Management](prompt-management.md)**: Prompt versioning and A/B testing

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary value of distributed tracing for LLM applications?", "options": ["Reducing API costs", "Following the full request path through preprocessing, retrieval, generation, and postprocessing to identify bottlenecks and failures", "Improving model accuracy", "Reducing code complexity"], "correct": 1, "explanation": "Distributed tracing shows the complete request path: user input → preprocessing → retrieval → generation → postprocessing → response. This lets you identify where latency comes from, which step failed, and where costs accumulate — essential for debugging production issues."}]'</div>

<div class="flashcard-deck" data-deck-id="llmops-platforms" data-cards='[
  {"front": "What are the five categories of LLMOps platforms?", "back": "Tracing and observability, evaluation platforms, prompt management, gateway/router, and fine-tuning platforms. Most teams adopt too early."},
  {"front": "What should teams start with before reaching for an LLMOps platform?", "back": "Structured JSON logs and git. These are simple, free, and have no vendor lock-in. Add platforms only when you need distributed tracing or team collaboration."},
  {"front": "What are the four categories of key production metrics?", "back": "Quality metrics (eval pass rate, user satisfaction), performance metrics (P50/P95 latency, TTFT), cost metrics (cost per query, cost per successful task), and reliability metrics (error rate, timeout rate)."},
  {"front": "When is a commercial LLMOps platform appropriate?", "back": "When you have a growing team in production and need managed, feature-rich tooling for collaboration. The trade-off is cost and vendor lock-in."},
  {"front": "What is the purpose of distributed tracing for LLM apps?", "back": "Following the full request path through preprocessing, retrieval, generation, and postprocessing to identify bottlenecks, failures, and cost accumulation points."},
  {"front": "What are the open-source LLMOps options mentioned?", "back": "Langfuse and Phoenix are mentioned as free, customizable options that require self-hosting and maintenance. They bridge the gap between basic logging and commercial platforms."},
  {"front": "What cost metrics matter most in production LLM apps?", "back": "Cost per query, cost per successful task, and cost attribution by feature. These help identify which features are expensive and where to optimize spending."}
]'></div>
