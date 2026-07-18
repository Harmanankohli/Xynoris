---
title: Production Monitoring & Observability
tags:
  - genai
  - ai-engineering
  - monitoring
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Production Monitoring & Observability

## TL;DR

Traditional monitoring breaks on LLM apps — non-deterministic outputs mean no single "correct" answer, degradation is slow instead of sudden, and costs can explode without warning. Three observability layers catch the failures traditional tools miss: trace-level (full request path), eval-level (continuous quality evaluation), and aggregate-level (dashboards and alerting). Drift detection must cover semantic drift, retrieval drift, and user behavior drift — not just input stats.

???+ eli5 "🧸 Explain Like I'm 5"
    Normal software monitoring checks "did the server crash?" — but LLM apps can silently get worse over time without crashing. Monitoring an LLM app is like watching the quality of a customer service team: you need to sample calls, score responses, track costs, and notice when the answers drift from good to mediocre. The three layers are: trace every request end-to-end, continuously score output quality, and watch aggregates on a dashboard.

---

## Intuition

Traditional software monitoring asks: "Is the service up? Are errors within threshold? Is latency acceptable?" LLM monitoring asks these too, but also: "Is the output quality good? Is the model hallucinating more? Are users satisfied?" — questions that don't have simple binary answers.

---

## How It Works

### Three Observability Layers

```mermaid
graph TD
    A[Production Traffic] --> B[Trace-Level]
    A --> C[Eval-Level]
    A --> D[Aggregate-Level]

    B --> B1[Full request path]
    B --> B2[Intermediate steps]
    B --> B3[Latency breakdown]

    C --> C1[Sample traffic]
    C --> C2[Run evals]
    C --> C3[Quality scores]

    D --> D1[Dashboards]
    D --> D2[Alerting]
    D --> D3[Trend detection]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Trace-Level Observability

```python
class ProductionMonitor:
    """Monitor LLM production traffic."""

    def __init__(self, sample_rate: float = 0.01):
        self.sample_rate = sample_rate
        self.metrics: list[dict] = []

    def log_request(self, trace: dict):
        """Log a traced request for analysis."""
        self.metrics.append({
            "trace_id": trace["trace_id"],
            "latency_ms": trace["total_latency_ms"],
            "tokens": sum(s["tokens"] for s in trace["steps"]),
            "cost": sum(s["cost"] for s in trace["steps"]),
            "error": trace.get("error"),
            "timestamp": time.time(),
        })

    def run_quality_check(self, trace: dict) -> dict:
        """Run automated quality check on sampled requests."""
        if random.random() > self.sample_rate:
            return None

        # LLM-as-judge evaluation
        quality_score = self.judge.evaluate(
            input=trace["query"],
            output=trace["output"],
            rubric="Rate helpfulness and accuracy 1-5"
        )

        return {
            "trace_id": trace["trace_id"],
            "quality_score": quality_score,
            "timestamp": time.time(),
        }
```

### Drift Detection

**Semantic drift:** Output distribution changes over time.
```python
def detect_semantic_drift(current_outputs: list[str],
                          baseline_outputs: list[str],
                          threshold: float = 0.1) -> bool:
    """Detect if output distribution has shifted."""
    current_embeddings = embed(current_outputs)
    baseline_embeddings = embed(baseline_outputs)

    # Compare distributions (e.g., MMD or KL divergence)
    drift_score = compute_distribution_distance(
        current_embeddings, baseline_embeddings
    )
    return drift_score > threshold
```

**Retrieval drift:** Knowledge base staleness.
- Monitor retrieval result freshness
- Track document update frequency
- Alert on stale knowledge base

**User behavior drift:** Query distribution shifts.
- Monitor query topic distribution
- Detect new use cases or seasonal patterns
- Alert on sudden traffic pattern changes

### Incident Response

When quality drops:

1. **Isolate the cause:**
   - Was there a prompt change? → Rollback prompt
   - Was the model updated? → Check model version
   - Is the data stale? → Refresh knowledge base
   - Did traffic patterns change? → Check query distribution

2. **Rollback strategies:**
   - Prompt rollback to previous version
   - Model rollback to previous version
   - Traffic shift to backup system

3. **Post-incident:**
   - Add failure to regression test set
   - Update monitoring thresholds
   - Document root cause

### Cost Monitoring

```python
class CostTracker:
    """Track and alert on LLM costs."""

    def __init__(self, daily_budget: float = 100.0):
        self.daily_budget = daily_budget
        self.costs: list[dict] = []

    def record(self, cost: float, feature: str, model: str):
        self.costs.append({
            "cost": cost,
            "feature": feature,
            "model": model,
            "timestamp": time.time(),
        })

    def daily_total(self) -> float:
        day_start = time.time() - 86400
        return sum(c["cost"] for c in self.costs
                  if c["timestamp"] > day_start)

    def check_budget(self) -> dict:
        total = self.daily_total()
        return {
            "total": total,
            "budget": self.daily_budget,
            "remaining": self.daily_budget - total,
            "alert": total > self.daily_budget * 0.8,
        }
```

---

## Interview Angle

**Common question phrasings:**

- "How do you monitor an AI feature in production?"
- "Your chatbot's quality dropped 10% this week — walk me through debugging"
- "Design the alerting system for a RAG application"
- "How do you detect and respond to drift in an LLM system?"

---

## Common Mistakes

- **No sampling**: Monitoring every LLM call is prohibitively expensive. Sample 1-10% for quality checks — that's plenty for detecting regressions, and the savings pay for better tracing.
- **No drift detection**: LLM quality degrades slowly, not suddenly. By the time error alerts trigger, you've already lost users. Drift detection catches it early.
- **No cost monitoring**: A single adversarial query can exhaust your daily budget.
- **No rollback plan**: Quality drops need fast rollbacks. If rolling back takes longer than an hour, your incident response is broken.
- **Monitoring only errors**: LLM "success" (200 response) doesn't mean quality is good.

---

## Connections

- **[AI Engineering Overview](index.md)**: Parent section
- **[LLMOps Platforms](llmops-platforms.md)**: Tooling for observability
- **[LLM Observability](../production-patterns/llm-observability.md)**: Observability patterns
- **[Evaluation-Driven Development](evaluation-driven-development.md)**: Quality evaluation methodology

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the three layers of LLM observability?", "options": ["Input, output, and model", "Trace-level (full request path), eval-level (continuous quality evaluation), and aggregate-level (dashboards and alerting)", "Frontend, backend, and database", "Development, staging, and production"], "correct": 1, "explanation": "LLM observability operates at three levels: trace-level captures the full request path with intermediate steps, eval-level runs automated quality checks on sampled traffic, and aggregate-level provides dashboards, alerting, and trend detection across all traffic."}, {"question": "Your LLM feature&#39;s quality dropped 10% this week. What is the first thing to check?", "options": ["Increase the model size", "Check if there was a recent prompt change, model update, data staleness, or traffic pattern shift — isolate the cause before applying fixes", "Retrain the model from scratch", "Add more guardrails"], "correct": 1, "explanation": "The first step is isolating the root cause. Was there a prompt change? Model provider update? Knowledge base staleness? Traffic pattern shift? Each cause has a different fix. Rolling back the most recent change is usually the fastest remediation."}]'</div>

<div class="flashcard-deck" data-deck-id="production-monitoring-observability" data-cards='[
  {"front": "Why does traditional monitoring break for LLM applications?", "back": "Non-deterministic outputs mean no single correct answer, degradation is slow instead of sudden, and costs can explode without warning. Quality is not a binary pass/fail."},
  {"front": "What are the three observability layers for LLM apps?", "back": "Trace-level (full request path with intermediate steps), eval-level (continuous quality evaluation on sampled traffic), and aggregate-level (dashboards, alerting, and trend detection)."},
  {"front": "What types of drift must LLM monitoring detect?", "back": "Semantic drift in output distribution, retrieval drift from knowledge base staleness, and user behavior drift from query distribution shifts over time."},
  {"front": "What sampling rate is recommended for quality evaluation?", "back": "1 to 10 percent of traffic. Monitoring every call is prohibitively expensive. Sampling is sufficient for detecting regressions and the savings pay for better tracing."},
  {"front": "What is the first step when production quality drops?", "back": "Isolate the cause: check for prompt changes, model updates, data staleness, or traffic pattern shifts. Each cause has a different remediation strategy."},
  {"front": "What are the three rollback strategies for quality incidents?", "back": "Prompt rollback to a previous version, model rollback to a previous version, and traffic shift to a backup system. Fast rollbacks are essential for incident response."},
  {"front": "What is the most common monitoring mistake teams make?", "back": "Monitoring only error codes. An HTTP 200 success response does not mean the output quality is good. The model can return valid HTTP responses with terrible output."}
]'></div>
