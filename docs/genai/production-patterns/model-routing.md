---
title: "Model Routing"
tags: ["genai", "production", "routing", "model-selection", "fallback", "gateway", "litellm"]
last_reviewed: 2026-07
---

# Model Routing

## TL;DR

Model routing directs each request to the best model based on complexity, cost, latency, and capability. Strategies range from **rule-based** (keyword/length heuristics) to **classifier-based** (trained router) to **LLM-as-router**. **Fallback chains** ensure reliability when providers fail; **LLM gateways** unify multi-provider access. A well-tuned router can reduce costs 40-70% with minimal quality loss.

---

## Intuition — The Hospital Triage Analogy

A hospital doesn't send every patient to the surgeon. A nurse (router) assesses symptoms and directs patients to the right specialist: a cold goes to a general practitioner (cheap model), a broken bone to an orthopedist (mid-tier model), a heart attack to a cardiologist (expensive model). The triage itself must be fast and cheap — you don't need a surgeon to diagnose a cold.

The key insight: most queries are simple. In typical production workloads, 60-80% of requests can be handled by the cheapest model. The router's job is to identify which 20-40% need the expensive model.

---

## How It Works

### 1. Routing Strategies

#### Rule-Based Routing
The simplest approach — deterministic rules based on observable features:

```python
def route_by_rules(query: str, metadata: dict) -> str:
    if len(query) < 50 and "?" in query:
        return "gpt-4o-mini"  # Simple question
    if "code" in query.lower() or "debug" in query.lower():
        return "claude-sonnet-4-20250514"  # Code tasks
    if metadata.get("is_premium_user"):
        return "gpt-4o"  # Premium tier
    return "gpt-4o-mini"  # Default to cheap
```

**Pros**: Zero latency overhead, deterministic, explainable.
**Cons**: Brittle, doesn't generalize, requires manual tuning.

#### Classifier-Based Routing
Train a lightweight classifier (BERT-small, distilled model) to predict query complexity:

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

class ComplexityRouter:
    def __init__(self, model_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.thresholds = {"simple": 0.3, "medium": 0.7}  # complexity scores

    def route(self, query: str) -> str:
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, max_length=128)
        with torch.no_grad():
            score = torch.sigmoid(self.model(**inputs).logits).item()

        if score < self.thresholds["simple"]:
            return "gpt-4o-mini"
        elif score < self.thresholds["medium"]:
            return "gpt-4o"
        else:
            return "o1"  # Reasoning model for complex queries
```

**Pros**: Learns from data, generalizes well, fast inference.
**Cons**: Needs labeled training data, adds ~10ms latency, can misclassify.

#### LLM-as-Router
Use a cheap, fast model to classify the query:

```python
def llm_router(query: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format=ComplexityClassification,  # structured output
        messages=[{
            "role": "system",
            "content": "Classify this query as: simple (factual, short answer), medium (analysis, explanation), complex (reasoning, code, multi-step)."
        }, {"role": "user", "content": query}]
    )
    classification = response.choices[0].message.parsed
    return {"simple": "gpt-4o-mini", "medium": "gpt-4o", "complex": "o1"}[classification.level]
```

**Pros**: Understands semantics, handles nuance, easy to update.
**Cons**: Adds latency (200-500ms) and cost per routing decision.

### 2. Cascading (Fallback Chains)

When a request fails or returns low quality, cascade to a more capable model:

```mermaid
flowchart LR
    A[Request] --> B[gpt-4o-mini]
    B -->|Success + high confidence| C[Return]
    B -->|Low confidence / error| D[gpt-4o]
    D -->|Success| C
    D -->|Error| E[claude-sonnet-4-20250514]
    E -->|Success| C
    E -->|Error| F["Fallback: cached / error"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

```python
FALLBACK_CHAIN = [
    ("gpt-4o-mini", {"max_retries": 1}),
    ("gpt-4o", {"max_retries": 2}),
    ("claude-sonnet-4-20250514", {"max_retries": 2}),
]

async def call_with_fallback(messages: list, tools: list = None) -> str:
    for model, config in FALLBACK_CHAIN:
        try:
            response = await call_llm(model, messages, tools)
            if is_high_quality(response):  # confidence check
                return response
        except (RateLimitError, TimeoutError, APIError) as e:
            log.warning(f"Model {model} failed: {e}, falling back")
            continue
    raise AllModelsFailedError("Fallback chain exhausted")
```

### 3. Multi-Provider Routing

Route across providers for cost optimization and reliability:

```mermaid
flowchart TD
    A[Request] --> B{Router}
    B -->|Simple| C["OpenAI: gpt-4o-mini"]
    B -->|Code| D["Anthropic: Claude"]
    B -->|Reasoning| E["OpenAI: o1"]
    B -->|Long context| F["Google: Gemini"]
    C --> G[Response]
    D --> G
    E --> G
    F --> G

linkStyle default stroke:#888,stroke-width:1.5px;
```

### 4. LLM Gateway Pattern

An LLM gateway sits between your application and providers, handling routing, fallback, caching, rate limiting, and observability:

```mermaid
flowchart LR
    A[Application] --> B[LLM Gateway]
    B --> C[Router]
    B --> D[Cache]
    B --> E[Rate Limiter]
    B --> F[Auth/Billing]
    C --> G[OpenAI]
    C --> H[Anthropic]
    C --> I[Google]
    C --> J[Local Models]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Gateway | Type | Key Features |
|---------|------|--------------|
| **LiteLLM** | Open-source | 100+ providers, unified API, load balancing |
| **Portkey** | SaaS / Open-source | Guardrails, caching, fallbacks, analytics |
| **Martian** | SaaS | Model routing with quality prediction |
| **OpenRouter** | SaaS | Multi-provider API, model marketplace |

---

## Key Equations

**Routing cost optimization** — the router minimizes expected cost subject to a quality constraint:

$$\min_{r} \sum_{i} P(r(q_i) = m) \cdot \text{cost}(m) \quad \text{s.t.} \quad \mathbb{E}[\text{quality}(r(q), q)] \geq \tau$$

where $r(q)$ is the routing function, $m$ is a model, and $\tau$ is the minimum quality threshold.

**Classifier accuracy impact** — if the router has accuracy $a$ on the "needs-expensive-model" class:

$$\text{Cost savings} = (1 - a) \cdot C_{\text{cheap}} + a \cdot C_{\text{expensive}} - C_{\text{always-expensive}}$$

With 80% simple queries, 90% router accuracy, and a 10x cost ratio: savings ≈ 68%.

**Latency budget** — the router's inference time must fit within the latency budget:

$$t_{\text{router}} + t_{\text{cheap}} \leq t_{\text{expensive}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The three equations capture the economics of model routing. The optimization problem says: choose
    a router r that minimizes total cost (the weighted sum of each model's cost, where the weight is
    how often the router sends queries to that model), subject to average quality staying above
    threshold τ. The classifier accuracy formula shows the cost benefit: if 80% of queries are simple
    and a 90%-accurate router sends them to the cheap model, you avoid paying expensive-model costs
    on 72% of queries. The latency budget constraint is simple but critical: the router itself must be
    fast. If routing a query takes as long as running the expensive model, you've saved money but added
    latency — defeating the purpose. A good router (a small classifier or embedding lookup) adds
    under 10ms and enables a 5-10x cost reduction on typical workloads.

Otherwise routing adds latency without benefit.

---

## Code Implementation

### LiteLLM Gateway

```python
# litellm_config.yaml
model_list:
  - model_name: gpt-4o
    litellm_params:
      model: openai/gpt-4o
      api_key: os.environ/OPENAI_API_KEY
  - model_name: gpt-4o
    litellm_params:
      model: azure/gpt-4o
      api_base: os.environ/AZURE_ENDPOINT
      api_key: os.environ/AZURE_API_KEY
  - model_name: claude-sonnet
    litellm_params:
      model: anthropic/claude-sonnet-4-20250514
      api_key: os.environ/ANTHROPIC_API_KEY

router_settings:
  routing_strategy: "simple-shuffle"  # or "latency-based", "cost-based"
  num_retries: 2
  timeout: 30

# Usage (drop-in OpenAI replacement)
from litellm import completion

response = completion(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
    fallbacks=["claude-sonnet"]  # Auto-fallback on failure
)
```

### Custom Router with Quality Check

```python
from pydantic import BaseModel
from typing import Literal

class RoutingDecision(BaseModel):
    complexity: Literal["simple", "medium", "complex"]
    confidence: float
    reasoning: str

class ModelRouter:
    def __init__(self):
        self.models = {
            "simple": {"model": "gpt-4o-mini", "cost_per_1k": 0.00015},
            "medium": {"model": "gpt-4o", "cost_per_1k": 0.0025},
            "complex": {"model": "o1", "cost_per_1k": 0.015},
        }
        self.stats = {"simple": 0, "medium": 0, "complex": 0}

    async def route(self, query: str, context: dict = None) -> str:
        # Fast rule-based pre-filter
        if self._is_trivial(query):
            self.stats["simple"] += 1
            return self.models["simple"]["model"]

        # LLM-based classification for ambiguous cases
        decision = await self._classify(query)
        self.stats[decision.complexity] += 1
        return self.models[decision.complexity]["model"]

    def _is_trivial(self, query: str) -> bool:
        return len(query.split()) < 10 and "?" in query

    async def _classify(self, query: str) -> RoutingDecision:
        return client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            response_format=RoutingDecision,
            messages=[{
                "role": "system",
                "content": "Classify query complexity. Simple: factual lookup, short answer. Medium: explanation, analysis. Complex: multi-step reasoning, code generation, long-form writing."
            }, {"role": "user", "content": query}]
        ).choices[0].message.parsed

    def get_stats(self) -> dict:
        total = sum(self.stats.values())
        return {k: f"{v/total*100:.1f}%" for k, v in self.stats.items()}
```

### Fallback with Confidence Scoring

```python
import asyncio
from tenacity import retry, stop_after_attempt, wait_exponential

async def route_with_confidence(query: str) -> tuple[str, dict]:
    # Try cheap model first
    response = await call_model("gpt-4o-mini", query)
    confidence = assess_confidence(response)

    if confidence > 0.85:
        return response, {"model": "gpt-4o-mini", "routed_to": "cheap"}

    # Low confidence — escalate
    response = await call_model("gpt-4o", query)
    return response, {"model": "gpt-4o", "routed_to": "expensive", "reason": "low_confidence"}

def assess_confidence(response: str) -> float:
    """Heuristic confidence: hedging language, length, specificity."""
    hedging = ["I think", "maybe", "not sure", "approximately", "I'm not certain"]
    hedge_count = sum(1 for h in hedging if h in response.lower())
    base = 0.9
    return max(0.1, base - hedge_count * 0.15)
```

---

## Interview Angle

**Q: How would you design a model router for a production system?**

A: Three layers. First, a rule-based pre-filter for trivially simple queries (short, factual) — zero latency overhead. Second, a lightweight classifier (distilled BERT, ~10ms) for the remaining queries, trained on historical complexity labels. Third, a confidence check on the output — if the cheap model's response has high uncertainty (hedging language, low structured output confidence), cascade to the expensive model. Monitor routing accuracy and cost savings continuously.

**Q: What's the difference between routing and cascading?**

A: Routing decides *before* the call which model to use. Cascading decides *after* the call whether to retry with a better model. Routing is proactive (saves cost). Cascading is reactive (saves quality). Combine both: route optimistically, cascade on low confidence.

**Q: How do you handle provider outages?**

A: Multi-provider fallback chains. Health checks on each provider (lightweight ping every 30s). Circuit breaker pattern: if a provider fails 3x in 60s, skip it for the next 5 minutes. Route to alternative providers automatically. LiteLLM and Portkey handle this out of the box.

**Q: How do you evaluate router quality?**

A: Run the router on a labeled dataset where you know the optimal model for each query. Measure: routing accuracy (did it pick the right model?), cost savings vs. always-expensive baseline, quality delta (compare cheap vs. expensive model outputs on the same queries). Track in production with A/B testing.

---

## Common Follow-Up Questions

1. **Doesn't the router add latency?**

   A rule-based router adds ~0ms. A classifier adds ~10ms. An LLM-as-router adds ~300ms. The key constraint: `router_latency + cheap_model_latency < expensive_model_latency`. For GPT-4o-mini vs GPT-4o, the latency difference is often 500ms+, so even an LLM router can break even.

2. **How do you train the classifier?**

   Collect production queries, run them through both cheap and expensive models, label which model's output was acceptable. Train a binary classifier (cheap-sufficient vs. needs-expensive). Use the expensive model's output quality as the ground truth label.

3. **What about streaming + routing?**

   Route before streaming starts. Once a stream begins, you can't switch models mid-stream. If the first model's stream looks bad, you can cancel and restart with a better model, but the user sees the interruption.

4. **Can you route by modality?**

   Yes. Route text to text models, images to vision models, code to code-specialized models. Modality-based routing is simpler than complexity-based routing.

5. **How do gateways handle rate limits?**

   Load balancing across multiple API keys and providers. If OpenAI rate-limits you, the gateway transparently retries on Azure OpenAI or Anthropic. LiteLLM supports this with `model_list` fallbacks.

---

## Common Mistakes

- **Routing everything to the expensive model "just in case"**: Defeats the purpose. Most queries are simple. Trust the router, monitor quality, adjust thresholds.
- **No quality feedback loop**: If you never check whether cheap model outputs are good enough, you can't improve the router. Run periodic quality audits on routed queries.
- **Router trained on synthetic data**: Synthetic complexity labels don't match real production distribution. Train on actual production queries with real quality labels.
- **Ignoring latency in routing decisions**: The cheapest model isn't worth it if it's 10x slower. Optimize for cost * subject to * latency and quality constraints.
- **Single-provider dependency**: Even the best provider has outages. Always have a fallback provider. Use an LLM gateway to abstract provider specifics.
- **Not logging routing decisions**: You need to know which model handled which request for debugging, cost attribution, and router improvement. Every routing decision should be a trace span.

---

## Walkthrough

???+ example "Step 1: Routing Strategies — Rule-Based, Classifier, LLM-as-Router"
    Three approaches to decide which model handles each query. **Rule-based**: deterministic rules based on query length, keywords, user metadata — zero latency, fully explainable, but brittle and doesn't generalize. **Classifier-based**: a lightweight model (BERT-small, distilled) trained to predict query complexity — learns from data, ~10ms inference, but needs labeled training data. **LLM-as-Router**: uses a cheap model (GPT-4o-mini) to classify — understands semantics and handles nuance, but adds 200–500ms latency and per-routing cost. The latency budget constraint: router_latency + cheap_model_latency ≤ expensive_model_latency. If routing adds more latency than it saves, it degrades the user experience.

??? example "Step 2: Cascading & Fallback Chains"
    Cascading starts with the cheapest model and escalates to more capable ones on low confidence or failure. Pattern: gpt-4o-mini → gpt-4o → claude-sonnet → fallback. Each level has retry configuration. Confidence checks decide when to cascade: hedging language ("I think", "maybe"), low structured output confidence, or explicit error signals. Implement with retry logic (exponential backoff) and circuit breakers — if a provider fails 3x in 60s, skip it for the next 5 minutes. Cascading is reactive quality assurance, complementary to proactive routing. The optimal production strategy combines both: route optimistically to save cost, cascade on low confidence to maintain quality.

??? example "Step 3: Multi-Provider Routing — Cost and Reliability"
    Route across providers for both cost optimization and reliability. Each provider has different strengths: OpenAI (GPT-4o) for general reasoning, Anthropic (Claude) for code, Google (Gemini) for long context. Multi-provider routing lets you use the best model for each query type while maintaining fallbacks when one provider is down. The LLM Gateway pattern (LiteLLM, Portkey, OpenRouter) abstracts provider specifics — your application calls a single API, the gateway handles routing, fallback, caching, rate limiting, and observability. Gateway features include load balancing across API keys, transparent failover, and unified billing.

??? example "Step 4: LLM Gateway Pattern — The Unified Interface"
    An LLM Gateway sits between your application and LLM providers, providing routing, caching, rate limiting, auth/billing, and observability as a single service. LiteLLM is the most popular open-source gateway: it supports 100+ providers with a unified API, configurable routing strategies (simple-shuffle, latency-based, cost-based), and automatic fallbacks. Portkey adds guardrails and analytics. The gateway pattern lets you change model providers without changing application code, implement canary deployments (route 5% of traffic to a new model), and track per-model cost and latency centrally. In production, run the gateway as a separate service that scales independently of your application.

??? example "Step 5: Evaluating Router Quality & Continuous Optimization"
    Measure routing effectiveness on three axes: **cost savings** vs. always-expensive baseline (target 40–70% reduction), **quality delta** (compare cheap vs. expensive model outputs on the same queries), and **routing accuracy** (did the router pick the right model?). Run the router on a labeled dataset where you know the optimal model for each query. Build a feedback loop: log every routing decision, per-model cost, and quality score. Periodically audit a sample of cheap-model outputs to ensure they meet quality standards. The router itself needs monitoring — if the query distribution shifts, a classifier trained on last year's data may misroute today's queries. Re-train or update thresholds quarterly.

## Connections

- **Caching Strategies**: Cache results per model. If you route a query to GPT-4o-mini and cache the result, a future identical query skips both routing and inference.
- **LLM Observability**: Track routing decisions, per-model cost, quality by model, and routing accuracy. Observability is how you improve the router over time.
- **Structured Output**: Route structured output tasks to models with native schema support (GPT-4o with Structured Outputs) rather than models that need retry logic.
- **Streaming Architecture**: Route before streaming starts. Streaming + routing means committing to a model before seeing output quality.
- **Inference Optimization**: Routing to smaller models is the biggest inference optimization. A 3B model handling 70% of queries beats optimizing the 70B model's throughput.
- **→ [Agentic RAG Production](agentic-rag-production.md)**: Model routing applied to RAG agents — small models for query rewriting and retrieval grading, large models only for final generation.
- **→ [Cost Optimization](../inference-optimization/cost-optimization.md)**: Routing to smaller models is the single highest-ROI cost optimization — track per-model costs to tune routing policies.
- **→ [Small Language Models](../inference-optimization/small-language-models.md)**: The models that make routing viable — compact, efficient, and increasingly capable for high-volume simple tasks.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key difference between routing and cascading in model selection?", "options": ["Routing and cascading are the same concept with different names", "Routing decides before the call which model to use (proactive, saves cost); cascading decides after the call whether to retry with a better model (reactive, saves quality)", "Routing applies only to simple queries while cascading applies to complex ones", "Routing requires a classifier while cascading requires rule-based logic"], "correct": 1, "explanation": "Routing is proactive — you analyze the query before sending it to any model and select the best candidate upfront. Cascading is reactive — you start with a cheap model, evaluate its output quality, and escalate to a more capable model if confidence is low. The optimal production strategy combines both: route optimistically to save cost, then cascade on low confidence to maintain quality."}, {"question": "In the latency budget constraint for model routing, why must router_latency + cheap_model_latency ≤ expensive_model_latency?", "options": ["This constraint ensures the router never times out", "If routing adds more latency than it saves, users experience slower responses than just sending everything to the expensive model", "This constraint prevents the cheap model from being called too frequently", "This constraint ensures the router uses less memory than the models it routes to"], "correct": 1, "explanation": "The entire value proposition of routing is that it reduces cost without increasing latency. If the router takes 300ms and the cheap model takes 800ms (total 1100ms), but the expensive model would have responded in 900ms, routing has made the user experience worse. The router&#39;s latency overhead must fit within the gap between cheap and expensive model latencies."}, {"question": "Why is training a classifier router on synthetic complexity labels often ineffective in production?", "options": ["Synthetic labels are too expensive to generate", "Synthetic complexity labels don&#39;t match the real production query distribution — a query labeled &#39;complex&#39; synthetically may be trivially handled by a cheap model in practice", "Classifiers cannot learn from synthetic data", "Synthetic labels cause the classifier to overfit to the training set"], "correct": 1, "explanation": "Synthetic labels are generated by humans or LLMs making assumptions about what constitutes complexity. In production, query difficulty depends on the specific capabilities of each model, not abstract complexity. A query labeled &#39;complex&#39; might be perfectly handled by GPT-4o-mini because it falls within the model&#39;s training distribution. Training on actual production queries with real quality labels (from A/B testing or human evaluation) produces routers that reflect real model capabilities."}, {"question": "What is the circuit breaker pattern for handling provider outages in multi-provider routing?", "options": ["Circuit breaker redirects all traffic to a single backup provider permanently", "If a provider fails multiple times in a short window (e.g., 3 failures in 60s), the router skips that provider for a cooldown period, then probes it again", "Circuit breaker increases retry attempts to the failing provider", "Circuit breaker stores failed requests and replays them when the provider recovers"], "correct": 1, "explanation": "The circuit breaker pattern prevents wasting time on a provider that is clearly down. After N failures in a time window, the circuit opens and the router stops sending requests to that provider for a cooldown period. After the cooldown, the circuit enters a half-open state where a single probe request tests if the provider has recovered. This avoids cascading timeouts and reduces user-facing latency during outages."}, {"question": "According to the routing cost optimization formula, what is the expected cost savings when 80% of queries are simple, the router has 90% accuracy, and the expensive model costs 10x the cheap model?", "options": ["About 50% savings", "About 68% savings", "About 90% savings", "About 30% savings"], "correct": 1, "explanation": "With 80% simple queries and 90% router accuracy, 72% of all queries correctly go to the cheap model, 8% are incorrectly sent to cheap (quality risk), 2% incorrectly sent to expensive (wasted cost), and 18% correctly sent to expensive. The savings come from the 72% correctly routed to cheap at 1/10th the cost. Compared to always using the expensive model, the router achieves approximately 68% cost savings while maintaining quality on the 90% of routing decisions that are correct."}]'></div>

<div class="flashcard-deck" data-deck-id="model-routing" data-cards='[{"front": "What is the key difference between routing and cascading in model selection?", "back": "Routing decides before the call which model to use (proactive, saves cost). Cascading decides after the call whether to retry with a better model (reactive, saves quality). Combine both."}, {"front": "What are the three routing strategies for model selection?", "back": "Rule-based (keyword/length heuristics, 0ms overhead), classifier-based (trained BERT-small, ~10ms), and LLM-as-router (cheap model classifies query, ~300ms)."}, {"front": "What is the latency budget constraint for routing?", "back": "router_latency + cheap_model_latency ≤ expensive_model_latency. If routing adds more latency than it saves, users experience slower responses than always sending to the expensive model."}, {"front": "What cost savings can a well-tuned model router achieve?", "back": "40-70% cost reduction with minimal quality loss. When 60-80% of queries are simple, routing them to cheap models saves significantly while expensive models handle only the complex 20-40%."}, {"front": "What is an LLM gateway and what does it handle?", "back": "Sits between application and providers, handling routing, fallback, caching, rate limiting, and observability. Examples: LiteLLM (open-source, 100+ providers), Portkey, Martian, OpenRouter."}, {"front": "How do you evaluate router quality?", "back": "Run the router on a labeled dataset with known optimal models. Measure: routing accuracy, cost savings vs. always-expensive baseline, quality delta between cheap and expensive model outputs."}]'></div>

