---
title: "AI Gateways"
tags:
  - production-patterns
  - serving
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# AI Gateways

LiteLLM, Portkey, Kong AI Gateway, and API gateway patterns for routing, fallback, and monitoring of LLM requests.

## TL;DR

An AI gateway sits between your application and LLM providers, handling **routing** (send requests to the cheapest or fastest provider for each task), **fallback** (retry on different provider when one fails), **rate limiting**, **cost tracking**, and **observability**. Major options include **LiteLLM** (lightweight Python SDK, 100+ providers, best for simple routing), **Portkey** (control plane with guardrails, caching, fallbacks), and **Kong AI Gateway** (full API gateway with plugin ecosystem, best for enterprises already on Kong). Without a gateway, each provider integration is ad-hoc, cost is opaque, and failures cascade to users.

## Intuition

An AI gateway is the air traffic controller for your LLM traffic. Without it, every request is a direct flight from the application to a provider. If that provider's airport closes (outage, rate limit), the plane has nowhere to go and the passenger (user) is stranded.

With a gateway, you have a control tower that knows every airport's status: which runways are open (which providers are healthy), which have the best fuel prices (cost per token), and which have the shortest taxi times (latency). When a runway closes, the tower reroutes in milliseconds. The application just says "I need to fly from A to B" — the tower handles the rest.

LiteLLM is a small control tower for a single airport. Portkey adds radar (observability), weather forecasting (guardrails), and a holding pattern (caching). Kong is the control tower for an entire air force — enterprise-grade, plugin-based, designed for complex airspace.

## How It Works

### Core Gateway Architecture

```mermaid
graph LR
    App[Application] --> Gateway[AI Gateway]
    Gateway --> P1[Provider 1: OpenAI]
    Gateway --> P2[Provider 2: Anthropic]
    Gateway --> P3[Provider 3: OpenAI via Azure]
    Gateway --> P4[Provider 4: Self-hosted vLLM]
    Gateway --> Cache[Response Cache]
    Gateway --> Monitor[Monitoring & Cost Tracking]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Routing Strategies

1. **Cost-based routing**: Route to the cheapest provider that meets quality requirements. Track per-model pricing and route accordingly.
2. **Latency-based routing**: Route to the provider with the lowest historical P50/P99 latency for similar request patterns.
3. **Priority-based routing**: Try Provider A first; fall back to B if A fails or is rate-limited.
4. **Content-based routing**: Inspect request content to determine provider (e.g., simple queries to a small model, complex reasoning to a frontier model).

### LiteLLM in Detail

LiteLLM provides a unified interface across 100+ LLM providers. You configure providers in a config file and call them through a single `completion()` function:

```python
import litellm

# Unified call — LiteLLM routes to the right provider
response = litellm.completion(
    model="gpt-4o",  # or claude-3-opus, or gemini-1.5-pro
    messages=[{"role": "user", "content": "Hello"}],
    fallbacks=["claude-3-opus", "gemini-1.5-pro"],
    # If primary fails, try fallback providers automatically
)

# Cost tracking built in
print(f"Cost: ${response._cost:.4f}")
```

### Portkey in Detail

Portkey adds a control plane layer with:

- **Guardrails**: Input/output validation, PII redaction, content moderation before/after LLM call
- **Semantic caching**: Cache responses for semantically similar queries (not just exact-match)
- **Fallback chains**: Complex fallback logic with timeouts per hop
- **Observability**: Full request logging, cost breakdown per user/app, latency histograms

### Kong AI Gateway in Detail

Kong AI Gateway extends the standard Kong API gateway with AI-specific plugins:

- **AI Proxy**: Route to multiple LLM providers with load balancing
- **AI Request Transformer**: Modify prompts before sending (add system prompts, format messages)
- **AI Response Transformer**: Post-process responses (extract JSON, add citations)
- **AI Rate Limiting**: Token-aware rate limiting (count by tokens, not just requests)
- **AI Analytics**: Per-model latency, cost, error rates

## Code Implementation

### LiteLLM Router with Fallbacks

```python
import asyncio
import time
from dataclasses import dataclass, field
import random

@dataclass
class ProviderEndpoint:
    name: str
    model: str
    cost_per_1k_tokens: float
    latency_p50_ms: float
    is_healthy: bool = True
    consecutive_failures: int = 0

class LiteLLMRouter:
    def __init__(self):
        self.providers = [
            ProviderEndpoint("openai", "gpt-4o", 0.005, 1200),
            ProviderEndpoint("anthropic", "claude-3-opus", 0.015, 1500),
            ProviderEndpoint("gemini", "gemini-1.5-pro", 0.003, 900),
        ]
        self.fallback_order = ["openai", "anthropic", "gemini"]
        self.cache: dict[str, str] = {}

    async def complete(self, prompt: str, max_retries: int = 2) -> tuple[str, str]:
        """Route request with fallback. Returns (response, provider_name)."""
        # Check cache first
        cache_key = prompt.strip().lower()
        if cache_key in self.cache:
            return self.cache[cache_key], "cache"

        for provider_name in self.fallback_order:
            provider = next(p for p in self.providers if p.name == provider_name)
            if not provider.is_healthy:
                continue

            for attempt in range(max_retries):
                try:
                    response = await self._call_provider(provider, prompt)
                    provider.consecutive_failures = 0
                    self.cache[cache_key] = response
                    return response, provider.name
                except Exception as e:
                    provider.consecutive_failures += 1
                    if provider.consecutive_failures >= 3:
                        provider.is_healthy = False
                        print(f"Provider {provider.name} marked unhealthy")
                    await asyncio.sleep(0.1 * (attempt + 1))

        raise RuntimeError("All providers exhausted")

    async def _call_provider(self, provider: ProviderEndpoint, prompt: str) -> str:
        # Simulate API call with latency
        latency = random.gauss(provider.latency_p50_ms / 1000, 0.2)
        latency = max(latency, 0.1)
        await asyncio.sleep(latency)

        # Simulate random failures (5% chance)
        if random.random() < 0.05:
            raise ConnectionError(f"{provider.name} returned 429")

        cost = len(prompt.split()) * provider.cost_per_1k_tokens / 1000
        return f"[{provider.name.upper()}] Response for: {prompt[:20]}... (cost: ${cost:.4f})"

# Demo
async def demo():
    router = LiteLLMRouter()
    prompts = [
        "What is the capital of France?",
        "Explain quantum computing",
        "Write a poem about AI",
    ]

    for prompt in prompts:
        try:
            response, provider = await router.complete(prompt)
            print(f"Provider: {provider} | {response}")
        except Exception as e:
            print(f"Failed: {e}")

    # Show provider health
    for p in router.providers:
        print(f"{p.name}: healthy={p.is_healthy}, "
              f"failures={p.consecutive_failures}")

asyncio.run(demo())
```

### Token-Aware Rate Limiter

```python
import time
from collections import deque

class TokenBucketRateLimiter:
    """Token-aware rate limiter for AI gateway."""

    def __init__(self, max_tokens_per_min: int = 1_000_000):
        self.max_tokens_per_min = max_tokens_per_min
        self.window = deque()  # (timestamp, tokens)

    def allow_request(self, estimated_tokens: int) -> bool:
        now = time.time()
        # Remove entries older than 1 minute
        while self.window and now - self.window[0][0] > 60:
            self.window.popleft()

        total_tokens = sum(t for _, t in self.window)
        if total_tokens + estimated_tokens > self.max_tokens_per_min:
            return False

        self.window.append((now, estimated_tokens))
        return True

# Demo
limiter = TokenBucketRateLimiter(max_tokens_per_min=1000)
for i in range(15):
    tokens = 100  # Approximate tokens for a typical request+response
    allowed = limiter.allow_request(tokens)
    print(f"Request {i+1} ({tokens} tokens): {'✅' if allowed else '❌ Blocked'}")
    time.sleep(0.2)
```

## Interview Angle

AI gateway questions test your ability to design the infrastructure layer around LLMs — not just the model, but the full system that routes, secures, and monitors it.

!!! info "What Interviewers Want to Hear"
    - **Provider diversity** — Never a single point of failure. Route across OpenAI, Anthropic, and self-hosted models. Failover is the minimum viable gateway feature.
    - **Cost-aware routing** — Different providers charge 5x differences for similar quality. A gateway that always routes to the cheapest capable provider saves 40-60% on inference costs.
    - **Fallback chains** — Design with timeout per hop. A slow provider should not block the fallback chain (use asyncio.wait with timeout).
    - **Observability first** — The gateway is the single point where all provider calls pass. Collect latency, cost, error rate, and cache hit rate here. Without it, you're blind to provider performance.

**Common question phrasings:**

- "Design an API gateway for a multi-provider LLM application."
- "How would you implement cost-aware routing across OpenAI, Anthropic, and a self-hosted LLaMA?"
- "What happens when all providers are rate-limiting you simultaneously?"
- "How do LiteLLM, Portkey, and Kong differ in their approach?"

## Common Follow-Up Questions

- **Q: Should the gateway handle authentication?**
  A: Yes, the gateway is the right place for API key validation, user authentication, and rate limiting per user/tenant. This keeps the upstream providers simple and the auth logic centralized.

- **Q: How does semantic caching work in an AI gateway?**
  A: The gateway embeds both the query and the response. When a new query arrives, it checks if a semantically similar query (cosine similarity > threshold) was cached. If so, return the cached response. This saves cost for common query patterns.

- **Q: How do you handle PII in prompts passing through the gateway?**
  A: The gateway should support PII redaction plugins. Before sending to the provider, replace emails, phone numbers, etc. with placeholders. After receiving the response, restore the original values.

- **Q: What metrics should the gateway export?**
  A: Per-provider: latency (P50, P95, P99), error rate, cost, tokens in/out, cache hit rate. Per-route: request count, latency, cost. Per-user: total cost, request count, error rate.

## Common Mistakes & Misconceptions

!!! warning "Watch Out"
    - **Mistake:** Using the gateway only for load balancing. The real value is fallback, cost tracking, and observability — load balancing is the least useful feature.
    - **Mistake:** Not setting timeouts per provider. A stuck provider blocks the entire request chain. Always use `asyncio.wait_for` or equivalent.
    - **Mistake:** Treating all providers as interchangeable. They have different output styles, latency profiles, and failure modes. The gateway must handle provider-specific quirks.
    - **Mistake:** Overlooking cost tracking. Without per-request cost attribution, you cannot do chargebacks, budget management, or optimization. Make cost tracking a first-class feature from day one.

## Connections

- **[Model Routing](model-routing.md)**: AI gateways often implement model routing as a core feature — send simple queries to small models, complex ones to frontier models.
- **[Caching Strategies](caching-strategies.md)**: Semantic caching at the gateway level reduces cost and latency for repeated query patterns.
- **[FinOps for LLMs](finops-llms.md)**: The gateway is the data source for cost allocation and unit economics. Without gateway-level cost tracking, FinOps is guesswork.
- **[LLM Observability](llm-observability.md)**: The gateway is the ideal observability instrumentation point — every request passes through it.

## Knowledge Check

<div class="quiz" data-questions='[
  {"question": "What is the most important function of an AI gateway beyond simple request forwarding?", "options": ["Response formatting", "Provider failover and fallback chains — automatically retrying failed requests on alternative providers", "Input validation", "Model fine-tuning"], "correct": 1, "explanation": "While load balancing is useful, the most critical gateway feature is provider failover. When one provider is down or rate-limited, the gateway should seamlessly route to an alternative provider without the application needing to handle provider-specific errors. A fallback chain with per-hop timeouts ensures reliability even when multiple providers are degraded."},
  {"question": "How does LiteLLM differ from Kong AI Gateway in its approach?", "options": ["They are identical products from different vendors", "LiteLLM is a lightweight Python SDK providing a unified interface across 100+ providers; Kong AI Gateway is a full API gateway with AI-specific plugins for enterprises already on the Kong ecosystem", "LiteLLM is for self-hosted models only; Kong is for cloud providers only", "Kong is open-source; LiteLLM is proprietary"], "correct": 1, "explanation": "LiteLLM is a thin Python SDK that standardizes the API call across providers — you write one completion() call and it handles provider-specific authentication, formatting, and error handling. Kong AI Gateway is a full enterprise API gateway (load balancing, auth, rate limiting) extended with AI-specific plugins for provider proxying, prompt transformation, and cost tracking."},
  {"question": "What is token-aware rate limiting in an AI gateway?", "options": ["Limiting requests based on the number of tokens in the request body only", "Accounting for both input and output tokens when enforcing rate limits, since a 100-token prompt with a 1000-token response consumes far more capacity than a short exchange", "Rate limiting based on the model name rather than token count", "Counting the number of unique tokens rather than total tokens"], "correct": 1, "explanation": "Standard request-based rate limiting (e.g., 100 requests/minute) is inadequate for LLMs because a single request can generate 1 token or 4096 tokens. Token-aware rate limiting tracks the total tokens consumed (input + output) per time window, providing fairer capacity allocation. Services like OpenAI already bill and rate-limit this way."},
  {"question": "What cache hit rate improvement does semantic caching provide over exact-match caching in an AI gateway?", "options": ["Semantic caching is always worse than exact-match caching", "Semantic caching can achieve 20-40% hit rate on workloads with high query variety, while exact-match caching typically achieves <5% for natural language queries", "Semantic caching and exact-match caching have identical hit rates", "Exact-match caching achieves 80%+ hit rate on typical LLM workloads"], "correct": 1, "explanation": "Natural language queries have almost infinite variety — exact same wording is rare. Semantic caching embeds queries and finds similar (not identical) matches via vector similarity. For customer support, FAQ, or documentation use cases where users ask about the same topics in different words, semantic caching routinely achieves 20-40% hit rates vs. <5% for exact-match."},
  {"question": "How should an AI gateway handle provider-specific error codes (e.g., OpenAI 429 vs. Anthropic 529)?", "options": ["Pass all errors directly to the application and let it handle retry logic", "Normalize error codes into a unified schema, implement provider-specific retry logic with exponential backoff, and trigger fallbacks before returning errors to the application", "Ignore all error codes and retry indefinitely", "Only handle 500-level errors; treat 400-level errors as application bugs"], "correct": 1, "explanation": "Different providers use different error codes and rate limit formats. The gateway should normalize them (e.g., all rate limits become a standard RateLimitExceeded error), apply appropriate backoff (OpenAI recommends waiting Retry-After seconds, Anthropic uses exponential backoff), and automatically trigger fallback providers before the user&#39;s request times out. The application should only see one unified error format."}
]'></div>

<div class="flashcard-deck" data-deck-id="ai-gateways" data-cards='[
  {"front": "What are the three main AI gateway options?", "back": "LiteLLM (lightweight Python SDK, 100+ providers), Portkey (control plane with guardrails and caching), Kong AI Gateway (enterprise API gateway with AI plugins)."},
  {"front": "What is the most important gateway feature?", "back": "Provider failover — automatic retry on alternative providers when one is down or rate-limited. Without it, provider outages cascade to users."},
  {"front": "How does semantic caching differ from exact-match caching?", "back": "Semantic caching embeds queries and finds similar (not identical) matches via vector similarity, achieving 20-40% hit rates vs. <5% for exact-match on natural language workloads."},
  {"front": "What metrics should the gateway export?", "back": "Per-provider: latency (P50/P95/P99), error rate, cost, tokens in/out, cache hit rate. Per-user: total cost, request count."},
  {"front": "How does token-aware rate limiting work?", "back": "Tracks total input + output tokens per time window instead of just request count, providing fairer capacity allocation for variable-length LLM requests."}
]'></div>

## References

- [LiteLLM Documentation](https://docs.litellm.ai/) — BerriAI
- [Portkey AI Gateway](https://portkey.ai/docs) — Portkey
- [Kong AI Gateway](https://konghq.com/products/ai-gateway) — Kong
- [Building a Generative AI Platform](https://huyenchip.com/2024/07/25/genai-platform.html) — Chip Huyen
