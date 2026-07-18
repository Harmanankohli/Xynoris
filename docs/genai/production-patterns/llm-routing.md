---
title: "LLM Routing"
tags:
  - production-patterns
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# LLM Routing

## TL;DR

LLM routing is the decision layer that directs each request to the optimal model — balancing cost, latency, quality, and availability. A router evaluates incoming requests against selection criteria (task type, required capabilities, latency budget, cost tolerance), then picks from a pool of models with known performance profiles. Three routing strategies dominate: **rule-based** (if-then-else by task category), **model-based** (a lightweight classifier predicts the best model), and **fallback chains** (try the cheapest model, escalate on failure). Production routers integrate with observability systems to adjust selection dynamically — if a model's error rate spikes, the router shifts traffic. The key insight is that routing isn't about picking the best model; it's about picking the *right enough* model for each request while staying within cost and latency constraints.

**Interview key**: Routing is a cost-quality-latency optimization problem. Know the three strategies, when to use each, and how fallback chains prevent total failure when a model goes down.

???+ eli5 "🧸 Explain Like I'm 5"
    LLM routing is like a restaurant host deciding which chef cooks each order. A simple order (grilled cheese) goes to the line cook (cheap, fast model). A complex order (beef Wellington) goes to the head chef (expensive, slow model). If the line cook burns the grilled cheese, the host sends it to the head chef to redo (fallback). The host watches how each chef is doing and adjusts — if the head chef is overwhelmed, simpler orders go to the line cook.

---

## Intuition — The Restaurant Kitchen Analogy

A restaurant kitchen has multiple chefs with different specialties and speeds:

- **Line cook**: Fast, cheap, handles simple dishes (grilled cheese, salads). Makes occasional mistakes but costs $20/hour.
- **Sous chef**: Moderately fast, moderate cost, handles medium-complexity dishes (pasta, steaks). Good reliability.
- **Head chef**: Slow, expensive, handles complex dishes (soufflés, tasting menus). Rarely makes mistakes but costs $80/hour.

The host (router) decides which chef gets each order based on:
- **Dish complexity** → Which chef has the right skill level?
- **How busy the kitchen is** → Can the head chef handle another order, or should we simplify?
- **Customer budget** → Is this a prix fixe (expensive) or a la carte (cheap)?
- **Time sensitivity** → Does the customer need it fast?

If the line cook messes up (model error, low quality), the order goes to the sous chef (fallback). If the sous chef also fails, it goes to the head chef (escalation).

```mermaid
flowchart TB
    subgraph Router["LLM Router"]
        A["Incoming Request"] --> B["Classify Request"]
        B --> C{"Complexity?"}
    end

    C -->|"Simple"| D["Cheap Model<br/>gpt-4o-mini<br/>$0.15/M tokens"]
    C -->|"Medium"| E["Balanced Model<br/>claude-sonnet-4<br/>$3/M tokens"]
    C -->|"Complex"| F["Best Model<br/>gpt-4o<br/>$10/M tokens"]

    D -->|"Error/Low quality"| E
    E -->|"Error/Low quality"| F

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## How It Works

### Selection Criteria

A router evaluates requests along four axes:

| Criterion | Examples | How to Measure |
|---|---|---|
| **Task type** | Summarization, extraction, chat, code gen, classification | Prompt classification or explicit API parameter |
| **Required capability** | Function calling, structured output, vision, 100K+ context | Model capability matrix |
| **Quality sensitivity** | Customer-facing, internal tool, one-off analysis | Explicit quality tier parameter |
| **Latency budget** | Real-time (<2s), interactive (<10s), batch (any) | SLO-defined thresholds |
| **Cost tolerance** | Low (cheapest acceptable), medium, high (best) | Per-request budget from user or feature |

### Routing Strategies

**1. Rule-Based Routing**

Simple if-then-else logic based on explicit request attributes:

```python
def route_rule_based(request: dict) -> str:
    task = request.get("task_type", "chat")
    budget = request.get("latency_budget_ms", 5000)

    if task == "classification":
        return "gpt-4o-mini"  # Fast enough, cheap
    elif task == "extraction":
        return "claude-haiku"  # Good at structured output
    elif task == "code_generation":
        return "claude-sonnet-4"  # Best at code
    elif task == "creative_writing":
        return "gpt-4o"  # Best quality
    elif budget < 2000:
        return "gpt-4o-mini"  # Fastest
    else:
        return "claude-sonnet-4"  # Default balanced
```

**Pros:** Simple, deterministic, easy to debug, zero latency overhead.
**Cons:** Brittle — doesn't adapt to model performance changes. Fixed rules miss edge cases.

**2. Model-Based Routing**

A lightweight classifier (often a small LLM or embedding model) predicts the best model:

```python
def route_model_based(request: dict) -> str:
    prompt = f"""Given this request, choose the best model:
    Request: {request['prompt'][:500]}
    
    Options:
    A. gpt-4o-mini — cheap, fast, good for simple tasks
    B. claude-sonnet-4 — balanced cost/quality
    C. gpt-4o — best quality, expensive
    
    Respond with just the letter."""
    
    result = classifier_model.generate(prompt)
    return {"A": "gpt-4o-mini", "B": "claude-sonnet-4", "C": "gpt-4o"}[result.strip()]
```

**Pros:** Adaptive — can learn which models work best for which requests. Handles nuanced decisions.
**Cons:** Adds latency (the classifier takes time and tokens). Needs training data or frequent tuning.

**3. Fallback Chains**

Try the cheapest acceptable model; escalate on failure:

```text
Request → gpt-4o-mini
  ├── Success → Return response
  └── Failure (error, low quality, refusal)
       → claude-sonnet-4
         ├── Success → Return response
         └── Failure
              → gpt-4o (final fallback)
                ├── Success → Return response
                └── Failure → Return error to user
```

**Pros:** Maximizes cost savings — most requests succeed on the first, cheapest attempt.
**Cons:** High latency on failures (multiple sequential attempts). Need clear "failure" criteria.

### Cost-Quality Trade-off

The core of routing is the cost-quality Pareto frontier:

$$Q_{total} = \frac{\sum_{i=1}^{N} w_i \cdot q_i}{\sum w_i} \quad \text{subject to} \quad C_{total} = \sum C_i \leq B$$

<!-- eli5-skip: explained in prose above -->

Read this as: maximize total quality (weighted average of per-request quality scores) subject to total cost not exceeding budget B. Each request i has a quality score q_i and weight w_i (importance).

| Symbol | Meaning |
|---|---|
| $Q_{total}$ | Overall quality metric |
| $w_i$ | Importance weight of request i |
| $q_i$ | Quality score of the model's response to request i (0-1) |
| $C_i$ | Cost of processing request i |
| $B$ | Total cost budget |

**Mini-example:** 100 requests. 80 simple (w=1) go to gpt-4o-mini ($0.15/M tokens, q=0.85). 20 complex (w=3) go to gpt-4o ($10/M tokens, q=0.98). Total cost = 80 × $0.0015 + 20 × $0.03 = $0.72. Weighted quality = (80×1×0.85 + 20×3×0.98) / (80 + 60) = (68 + 58.8) / 140 = 0.91.

???+ eli5 "🧸 Explain Like I'm 5"
    Cost-quality trade-off is like buying shoes. For everyday walking (simple requests), cheap sneakers are fine — they get the job done. For a wedding (important request), you buy expensive dress shoes. You don't wear $800 shoes to the grocery store, and you don't wear flip-flops to a wedding. The router figures out which "shoes" each request needs. Fallback chains are like bringing a backup pair — if the sneakers fall apart, you have dress shoes waiting.

---

## Code Implementation

### Complete LLM Router

```python
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from openai import OpenAI


class ModelTier(str, Enum):
    CHEAP = "gpt-4o-mini"
    BALANCED = "claude-sonnet-4"
    BEST = "gpt-4o"


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    EXTRACTION = "extraction"
    CHAT = "chat"
    CODE = "code_generation"
    CREATIVE = "creative_writing"


@dataclass
class ModelProfile:
    name: str
    cost_per_million_tokens: float
    avg_latency_ms: float
    quality_score: float
    supports_vision: bool
    supports_structured_output: bool
    supports_function_calling: bool


MODEL_PROFILES: dict[str, ModelProfile] = {
    "gpt-4o-mini": ModelProfile(
        name="gpt-4o-mini",
        cost_per_million_tokens=0.15,
        avg_latency_ms=800,
        quality_score=0.85,
        supports_vision=False,
        supports_structured_output=True,
        supports_function_calling=True,
    ),
    "claude-sonnet-4": ModelProfile(
        name="claude-sonnet-4",
        cost_per_million_tokens=3.00,
        avg_latency_ms=1500,
        quality_score=0.93,
        supports_vision=True,
        supports_structured_output=True,
        supports_function_calling=True,
    ),
    "gpt-4o": ModelProfile(
        name="gpt-4o",
        cost_per_million_tokens=10.00,
        avg_latency_ms=2500,
        quality_score=0.98,
        supports_vision=True,
        supports_structured_output=True,
        supports_function_calling=True,
    ),
}


@dataclass
class RouterRequest:
    prompt: str
    task_type: TaskType = TaskType.CHAT
    latency_budget_ms: int = 10000
    quality_tier: int = 1  # 0=cheapest, 1=balanced, 2=best
    requires_vision: bool = False
    requires_structured_output: bool = False


@dataclass
class RouterResult:
    model: str
    response: str
    latency_ms: float
    cost: float
    fallback_chain: list[str] | None = None


class LLMRouter:
    """Routes requests to optimal model with fallback chain."""

    def __init__(self):
        self.client = OpenAI()
        self._fallback_chain: dict[int, list[str]] = {
            0: ["gpt-4o-mini", "claude-sonnet-4", "gpt-4o"],
            1: ["claude-sonnet-4", "gpt-4o"],
            2: ["gpt-4o"],
        }

    def _check_capabilities(
        self, model: str, request: RouterRequest
    ) -> bool:
        profile = MODEL_PROFILES[model]
        if request.requires_vision and not profile.supports_vision:
            return False
        if (
            request.requires_structured_output
            and not profile.supports_structured_output
        ):
            return False
        return True

    def _call_model(self, model: str, prompt: str) -> tuple[str, float]:
        start = time.monotonic()
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
        latency = (time.monotonic() - start) * 1000
        content = response.choices[0].message.content
        return content, latency

    def _estimate_cost(
        self, model: str, prompt: str, response: str
    ) -> float:
        profile = MODEL_PROFILES[model]
        prompt_tokens = len(prompt.split()) * 1.3  # rough estimate
        completion_tokens = len(response.split()) * 1.3
        return (
            prompt_tokens * profile.cost_per_million_tokens / 1_000_000
            + completion_tokens
            * profile.cost_per_million_tokens
            / 1_000_000
        )

    def route(self, request: RouterRequest) -> RouterResult:
        tier = request.quality_tier
        candidates = self._fallback_chain.get(tier, self._fallback_chain[1])
        fallback_used = []

        for model in candidates:
            if not self._check_capabilities(model, request):
                continue

            try:
                response, latency = self._call_model(
                    model, request.prompt
                )
                cost = self._estimate_cost(
                    model, request.prompt, response
                )

                # Quality check: reject empty or very short responses
                if len(response.strip()) < 10:
                    raise ValueError("Response too short")

                return RouterResult(
                    model=model,
                    response=response,
                    latency_ms=latency,
                    cost=cost,
                    fallback_chain=(
                        fallback_used if fallback_used else None
                    ),
                )

            except Exception as e:
                fallback_used.append(model)
                print(f"Fallback from {model}: {e}")
                continue

        return RouterResult(
            model="none",
            response="All models failed",
            latency_ms=0,
            cost=0,
            fallback_chain=fallback_used,
        )


# Usage
router = LLMRouter()

requests = [
    RouterRequest(
        prompt="Classify this email as spam or not: 'Buy cheap watches!'",
        task_type=TaskType.CLASSIFICATION,
        quality_tier=0,  # Cheapest acceptable
    ),
    RouterRequest(
        prompt="Write a Python function to merge two sorted lists",
        task_type=TaskType.CODE,
        quality_tier=1,  # Balanced
    ),
    RouterRequest(
        prompt="Write a haiku about artificial intelligence",
        task_type=TaskType.CREATIVE,
        quality_tier=2,  # Best quality
    ),
]

for req in requests:
    result = router.route(req)
    print(
        f"\nTask: {req.task_type.value}"
        f"\nModel: {result.model}"
        f"\nLatency: {result.latency_ms:.0f}ms"
        f"\nCost: ${result.cost:.4f}"
        f"\nFallback: {result.fallback_chain or 'none'}"
        f"\nResponse: {result.response[:80]}..."
    )
```

### Observability-Integrated Router

```python
from collections import defaultdict
from datetime import datetime, timedelta


class AdaptiveRouter:
    """Router that adjusts model selection based on recent performance."""

    def __init__(self, window_minutes: int = 10):
        self.window = timedelta(minutes=window_minutes)
        self._performance: dict[str, list[dict]] = defaultdict(list)

    def record_result(
        self,
        model: str,
        success: bool,
        latency_ms: float,
        cost: float,
    ):
        self._performance[model].append({
            "timestamp": datetime.now(),
            "success": success,
            "latency_ms": latency_ms,
            "cost": cost,
        })

    def get_model_score(self, model: str) -> float:
        """Compute a composite score for a model based on recent data."""
        cutoff = datetime.now() - self.window
        recent = [
            r for r in self._performance[model]
            if r["timestamp"] > cutoff
        ]

        if not recent:
            return 0.5  # Default score for unknown models

        success_rate = sum(
            1 for r in recent if r["success"]
        ) / len(recent)
        avg_latency = sum(
            r["latency_ms"] for r in recent
        ) / len(recent)

        # Score: higher is better
        latency_score = max(0, 1 - avg_latency / 5000)
        return 0.6 * success_rate + 0.4 * latency_score

    def select_model(
        self, candidates: list[str], min_score: float = 0.3
    ) -> str | None:
        """Select the best model based on recent performance."""
        scored = [
            (m, self.get_model_score(m))
            for m in candidates
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        best_model, best_score = scored[0]
        if best_score >= min_score:
            return best_model

        # All models below threshold — return cheapest as fallback
        return candidates[0]
```

---

## Interview Angle

**Q1: What are the three LLM routing strategies and when would you use each?**

A: Rule-based routing uses if-then-else by task type — use when your request categories are well-defined and stable. Model-based routing uses a classifier to predict the best model — use when requests are nuanced and rules would be too complex. Fallback chains try cheapest-first, escalate on failure — use when cost optimization is critical and failures are acceptable for the cost savings.

**Q2: How do you decide when to fallback from one model to another?**

A: Define clear failure criteria: API error (timeout, rate limit, server error), quality check (response too short, refusal message, hallucination detected below confidence threshold), or content filter trigger. The fallback chain should escalate to progressively more capable (and expensive) models. Avoid falling back for transient errors — implement retries first.

**Q3: How does observability data feed into routing decisions?**

A: Track per-model metrics: success rate (recent 10-minute window), average and p95 latency, average cost per request, and quality scores (from feedback or eval). An adaptive router adjusts selection weights based on these metrics — if a model's error rate spikes, the router shifts traffic to alternatives. Observability is the feedback loop that makes routing dynamic rather than static.

**Q4: What's the trade-off between cost savings and latency in fallback chains?**

A: Fallback chains save cost (most requests succeed on the cheap model) but add latency on failures (multiple sequential attempts). If 90% of requests succeed on the first model, the average latency is low. If 50% fail, the average latency doubles or triples. Measure the failure rate and adjust the chain — if a model fails too often, it shouldn't be first in the chain.

**Q5: How would you route requests in a multi-tenant system with different SLOs?**

A: Each tenant specifies their SLOs (latency budget, quality tier, cost cap). The router maintains tenant-specific routing policies. A paying customer gets higher quality tier than a free tier user. Implement tenant-aware routing with fallback chains per tenant. Monitor per-tenant metrics to verify SLO compliance.

**Q6: What's the "cold start" problem in model routing and how do you handle it?**

A: When introducing a new model, you have no performance data. Start with a small fraction of traffic (canary, e.g., 5%) using random or shadow routing. Compare results against the incumbent model. Gradually increase traffic as confidence grows. Use Bayesian bandits for automated traffic allocation based on observed performance.

**Q7: How do you handle model-specific rate limits in routing?**

A: Track rate limit state per model per API key. If a model is rate-limited, exclude it from candidate selection until the window resets. Implement a "circuit breaker" — if a model returns rate limit errors for 3+ consecutive requests, pause traffic for 60 seconds. Distribute requests across multiple API keys if needed.

---

## Common Mistakes

- **Static routing that ignores model health**: If gpt-4o-mini goes down and your router still routes 80% of traffic to it, 80% of requests fail. Route based on live health data, not a static config file.
- **No clear failure criteria**: "Is the response bad?" is subjective. Define objective criteria: empty response, refusal keywords ("I cannot," "I'm sorry"), response too short, or confidence below threshold.
- **Ignoring the cost of the routing decision itself**: A model-based router uses tokens to classify — those tokens cost money and add latency. The routing overhead can eat into the savings from better model selection.
- **Routing solely on model name without task fit**: gpt-4o-mini is excellent for classification but mediocre for code generation. Route on task capability, not just cost tier. A model's quality score varies by task.
- **No canary for new models**: Deploying a new model to 100% of traffic without validation is risky. Start with 5% canary, compare metrics, ramp up gradually.
- **Single fallback depth**: A chain of [cheap → expensive] means if both models fail, the request fails. Add a third fallback or a "degraded mode" response. At minimum, return a graceful error to the user.
- **Not accounting for model-specific context windows**: A 200K-context model costs more but can handle large documents. Routing a 50K-token request to a 16K-context model guarantees failure. Check context window requirements before routing.

---

## Connections

- **[Model Routing](model-routing.md)**: The companion overview page. Covers routing concepts at a higher level; this page dives into implementation strategies and fallback chains.
- **[OpenTelemetry for GenAI](opentelemetry-genai.md)**: Routing depends on observability data. OTel provides the metrics (latency, cost, error rate per model) that inform routing decisions.
- **[FinOps for LLMs](finops-llms.md)**: Routing is the primary cost optimization lever in production. FinOps tracks the cost impact of routing decisions.
- **[AI Gateways](ai-gateways.md)**: Gateways are the natural deployment location for routers — they intercept all LLM traffic and can apply routing logic at the proxy layer.
- **[SRE for AI](sre-for-ai.md)**: Fallback chains and health-aware routing are SRE patterns. Error budgets for each model guide when to fall back.
- **[Caching Strategies](caching-strategies.md)**: Cache hits bypass routing entirely. The caching layer should be checked before the router to save cost on repeated requests.

---

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the three primary LLM routing strategies?", "options": ["Random, round-robin, priority", "Rule-based, model-based, and fallback chains", "Geographic, latency-based, and cost-based", "Static, dynamic, and predictive"], "correct": 1, "explanation": "Rule-based routing uses if-then-else by request attributes (task type, latency budget). Model-based routing uses a classifier to predict the best model. Fallback chains try the cheapest model first and escalate to more expensive models on failure. Each strategy trades off simplicity, adaptivity, and cost savings."}, {"question": "What is the primary benefit of a fallback chain routing strategy?", "options": ["It always uses the cheapest model", "It maximizes cost savings by succeeding on the cheapest model for most requests while ensuring reliability through escalation", "It reduces latency by parallel execution", "It eliminates the need for error handling"], "correct": 1, "explanation": "Fallback chains try the cheapest acceptable model first. Most requests succeed there, saving significant cost. When the cheap model fails (error, low quality, refusal), the request escalates to a more capable (and expensive) model. This combines cost efficiency with reliability — you pay more only when you need to."}, {"question": "How should you define failure criteria for fallback chains?", "options": ["Any exception from the API is a failure", "Define objective criteria: API errors, empty or refusal responses, short responses below a length threshold, and quality checks like confidence scores", "Only use human review to determine failure", "Failure is defined by the model returning any response"], "correct": 1, "explanation": "Clear, objective failure criteria are essential. Standard criteria include: API/network errors, empty responses, refusal keywords (&#39;I cannot&#39;, &#39;I&#39;m sorry&#39;), responses shorter than a threshold, and confidence below a cutoff. Subjective quality judgments should be avoided in the routing hot path."}, {"question": "What is a critical risk of using a model-based (classifier) router?", "options": ["It is too slow for any use case", "The routing decision itself consumes tokens and adds latency — overhead that can eat into the savings from better model selection", "It requires a human to approve each routing decision", "It only works with open-source models"], "correct": 1, "explanation": "A model-based router calls a classifier model (which uses tokens and takes time) to decide which model to use. If the classifier costs $0.001 per request and the savings from better routing is $0.0005, the router costs more than it saves. Measure routing overhead and ensure it doesn&#39;t negate the benefits."}, {"question": "Why is routing on model name alone insufficient?", "options": ["Model names are all the same", "Different models have different capabilities — gpt-4o-mini excels at classification but is mediocre at code. Route on task capability matching, not just cost tier", "Model names are too long to parse", "Routing by model name is always sufficient"], "correct": 1, "explanation": "Model quality varies by task. gpt-4o-mini is excellent for classification (near gpt-4o quality at 1/60th the cost) but significantly worse at code generation. Route based on the model&#39;s demonstrated capability for the specific task type, not on its general reputation or cost tier alone."}]'></div>

