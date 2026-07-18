---
title: "Design an LLM Gateway"
tags:
  - genai
  - llm
  - api-gateway
  - routing
  - observability
  - governance
last_reviewed: 2026-07
---

# Design an LLM Gateway

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Serving Frameworks](../../genai/inference-optimization/serving-frameworks.md)
    - [Continuous Batching](../../genai/inference-optimization/continuous-batching.md)

???+ eli5 "🧸 Explain Like I'm 5"
    An LLM gateway is like a smart receptionist in front of many AI providers: your app sends one request, and the gateway decides whether to call GPT-4, Claude, or your company's own model based on cost, speed, and availability. It also acts as a security desk — caching repeated questions, stripping personal data from prompts, enforcing rate limits so one team can't hog the budget, and logging everything for cost accounting.

## Problem Statement

> **Interviewer prompt:** Design a unified LLM API gateway that abstracts multiple LLM providers (OpenAI, Anthropic, Google, self-hosted) behind a single interface. The gateway must handle 10K+ requests per second, provide intelligent model routing, enforce rate limits, track costs per team, cache repeated queries, redact PII, and integrate guardrails — all while maintaining sub-100ms overhead on top of the provider's native latency.

## Clarifying Questions to Ask

- **Providers**: Which LLM providers must be supported? Are we also routing to self-hosted models (vLLM, TGI)?
- **Routing strategy**: Is routing based on cost, latency, quality, or a combination? Can teams pin specific models?
- **Multi-tenancy**: How many tenant teams? Is cost attribution per-team, per-user, or per-request?
- **Compliance**: Are there data residency requirements? Must prompts/responses be logged, or are there privacy constraints?
- **Streaming**: Must the gateway support streaming (SSE) responses, or is synchronous sufficient?

## High-Level Architecture

```mermaid
graph TD
    A[Client Application] --> B[API Gateway<br/>Auth + Rate Limit]
    B --> C[Request Normalizer]
    C --> D[PII Redactor]
    D --> E[Guardrails<br/>Pre-flight]
    E --> F{Model Router}
    F -->|Cost-optimized| G[OpenAI API]
    F -->|Low-latency| H[Self-Hosted<br/>vLLM]
    F -->|High-quality| I[Anthropic API]
    F -->|Multimodal| J[Google API]
    G --> K[Response Normalizer]
    H --> K
    I --> K
    J --> K
    K --> L[Guardrails<br/>Post-flight]
    L --> M[PII Scrubber<br/>Response]
    M --> N[Cache Writer]
    N --> O[Response to Client]

    P[Cache Layer<br/>Redis] -.->|Hit| O
    E -.->|Cache check| P

    Q[Cost Tracker] --> R[Billing DB]
    S[Observability<br/>Metrics + Logs] --> T[Dashboard]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is primarily an **infrastructure and routing system**, but incorporates several ML-adjacent components:

1. **Semantic caching**: Embed queries and match against a cache of previously answered questions. If similarity > threshold, return cached response.
2. **Model routing (optional ML)**: A lightweight classifier that predicts which model will produce the best response for a given query type, optimizing for cost/quality tradeoff.
3. **PII detection**: NER model or regex-based detector to identify and redact personally identifiable information from prompts and responses.
4. **Content moderation**: Classify prompts/responses for policy violations before forwarding.

### Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Caching strategy | Semantic (embedding) + exact match | Catches paraphrases; exact match for deterministic queries |
| Routing | Rule-based + optional ML classifier | Rules are transparent; ML adds marginal value for complex routing |
| PII redaction | Regex + NER hybrid | Regex catches structured PII (SSN, email); NER catches names, addresses |
| Provider abstraction | Unified request/response schema | Single interface regardless of provider; convert at the edge |

### Evaluation Metrics

| Component | Metric |
|-----------|--------|
| Routing accuracy | % requests routed to optimal provider (cost/quality) |
| Cache hit rate | % requests served from cache (target: 15–30%) |
| PII redaction recall | % PII instances caught (target: >99%) |
| Gateway overhead | p99 added latency (target: <100ms) |
| Availability | Uptime (target: 99.99%) |
| Cost savings | Reduction vs. naive single-provider routing |

## Step 2: Data

### Request Schema (Unified Format)

```json
{
  "model": "auto",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Summarize this contract."}
  ],
  "temperature": 0.7,
  "max_tokens": 1024,
  "stream": true,
  "metadata": {
    "team": "legal",
    "user_id": "u-12345",
    "cost_center": "CC-LEGAL-001"
  },
  "routing": {
    "strategy": "cost_optimized",
    "fallback": true,
    "max_latency_ms": 5000
  }
}
```

### Response Schema (Normalized)

```json
{
  "id": "gw-req-abc123",
  "model_used": "claude-3-5-sonnet",
  "provider": "anthropic",
  "choices": [
    {
      "message": {"role": "assistant", "content": "..."},
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 512,
    "completion_tokens": 256,
    "total_cost_usd": 0.0048
  },
  "latency_ms": 1200,
  "cache_hit": false,
  "guardrails_triggered": []
}
```

### Cost & Usage Data

- **Per-request logging**: Provider, model, tokens, latency, cost, cache status, team, user.
- **Aggregations**: Hourly rollups per team/model/provider for billing dashboards.
- **Retention**: Raw request logs retained 30 days (configurable); aggregated metrics retained 1 year.

## Step 3: Model

### Semantic Cache

- **Embedding model**: `text-embedding-3-small` (OpenAI) or self-hosted E5-Small (33M params) for cost savings.
- **Storage**: Qdrant or Redis with vector search capability.
- **Similarity threshold**: Cosine similarity > 0.95 for cache hit. Below that, forward to provider.
- **Cache key**: Embedding of the normalized prompt (strip metadata, lowercase, collapse whitespace).
- **TTL**: 24 hours default, configurable per route. No caching for streaming requests.
- **Invalidation**: Purge cache entries when underlying model version changes.

### Model Router

**Rule-based layer** (primary):

| Condition | Route |
|-----------|-------|
| `routing.strategy == "cost_optimized"` | Cheapest model that meets quality threshold |
| `routing.strategy == "low_latency"` | Nearest self-hosted endpoint |
| `routing.strategy == "high_quality"` | GPT-4o or Claude Opus |
| `model != "auto"` | Direct to specified model |
| Prompt > 100K tokens | Only models with 128K+ context |

**ML-based layer** (optional enhancement):
- Train a lightweight classifier (DistilBERT, ~66M params) on historical (prompt, best_model, quality_score) triples.
- Predicts the probability that each available model will produce a high-quality response for the given prompt type.
- Used as a tiebreaker when multiple models satisfy the routing constraints.

### PII Detection

- **Structured PII**: Regex patterns for SSN, email, phone, credit card (Luhn-valid), IP address.
- **Unstructured PII**: Fine-tuned BERT-NER model for names, addresses, organizations. Trained on anonymized support ticket data.
- **Redaction**: Replace detected PII with type-labeled placeholders (`[SSN]`, `[EMAIL]`). Restore on response if `unmask_response: true`.

### Guardrails

- **Pre-flight**: Block prompts containing policy violations (jailbreaks, harmful content). Use a lightweight classifier (DeBERTa-base, 86M params).
- **Post-flight**: Validate responses for hallucination markers, PII leakage, and policy violations before returning to client.
- **Configurable per team**: Each team can enable/disable specific guardrail rules.

## Step 4: Serving & Inference

### Request Flow

```text
Client request arrives (10K req/s peak)
  → Auth (JWT validation): ~2ms
  → Rate limit check (Redis token bucket): ~2ms
  → Request normalization: ~1ms
  → PII detection + redaction: ~10ms
  → Pre-flight guardrails: ~15ms
  → Cache lookup (Redis vector search): ~10ms
  → [If cache miss] Model routing: ~1ms
  → [If cache miss] Provider API call: 500ms–5s (varies)
  → Response normalization: ~2ms
  → Post-flight guardrails: ~15ms
  → Cache write (async): ~5ms
  → Cost logging (async): ~2ms
  → Total overhead: <50ms (excluding provider latency)
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Peak requests/sec | 10,000 |
| Concurrent streaming connections | 50,000 |
| Gateway nodes | 20 (Kubernetes pods) |
| Cache hit rate | 15–30% |
| Cache size | 10M entries (~50GB in Qdrant) |
| Average gateway overhead | <50ms |
| p99 gateway overhead | <100ms |
| Availability target | 99.99% |

### Infrastructure

- **Gateway**: 20 stateless pods behind a load balancer. Each pod handles 500 req/s.
- **Rate limiting**: Redis-backed sliding window. Per-team, per-user, and per-model limits.
- **Cache**: Redis cluster (6 nodes) for exact match; Qdrant (3 nodes) for semantic cache.
- **Provider failover**: Circuit breaker pattern. If provider A fails 3x in 10s, route to provider B for 30s.
- **Streaming**: SSE (Server-Sent Events) passthrough. Gateway buffers only the first chunk for guardrail check, then streams the rest.

!!! warning "Streaming + Guardrails"
    Post-flight guardrails on streaming responses require buffering the full response before delivery, which defeats the purpose of streaming. Two strategies: (1) only check the first 200 tokens for fast policy violations, then stream the rest unchecked, or (2) run an async guardrail check and retroactively flag violations in the observability layer.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Routing accuracy**: 5K labeled (prompt, optimal_provider) pairs. Target: >90% agreement with human preference.
- **PII redaction**: 10K test prompts with annotated PII spans. Target: >99% recall, >95% precision.
- **Cache quality**: Measure semantic cache hit rate vs. quality degradation. Cached responses should have <2% quality regression vs. fresh responses.

### Online Monitoring

- **Provider health**: Latency, error rate, and availability per provider. Alert on p99 >2x baseline.
- **Cost tracking**: Real-time dashboards per team, per model, per provider. Alert when team budget exceeds 80% of allocation.
- **Guardrail trigger rate**: Track how often guardrails block or modify requests. Alert on sudden spikes (may indicate prompt injection attempts).

### A/B Testing

- Route 5% of traffic through a new model provider and compare quality metrics (user ratings, task completion) and cost.
- Test routing strategies: cost-optimized vs. quality-first. Measure impact on user satisfaction.

## Step 6: Edge Cases & Scale

### Provider Outage Handling

- Circuit breaker: After 5 consecutive failures from a provider, stop routing to it for 60s.
- Automatic failover: Route to the next-best provider based on the routing strategy.
- Graceful degradation: If all providers are down, return cached responses with a staleness warning.

### Token Counting & Context Limits

- Count tokens using `tiktoken` (OpenAI) or provider-specific tokenizers.
- Truncate conversation history to fit within the model's context window before sending to the provider.
- Alert if truncation removes >50% of the prompt — this indicates the client needs a different model or conversation summarization.

### Multi-Modal Requests

- Normalize image/audio inputs across providers. Store base64-encoded media in object storage and pass references to providers that support URLs.
- Route to providers that support the required modality (e.g., GPT-4o for vision, Gemini for video).

### Cost Optimization

- **Prompt caching**: For system prompts that are repeated across requests, use provider-side prompt caching (OpenAI, Anthropic) to reduce token costs by 50–90%.
- **Batch API**: For non-urgent requests, route to provider batch APIs (50% cost reduction, 24h latency).
- **Model tiering**: Use cheaper models (GPT-4o-mini, Haiku) for simple tasks; reserve expensive models for complex ones.

## Common Mistakes

1. **No provider failover**: Depending on a single LLM provider creates a single point of failure. Always have at least two providers configured.
2. **Ignoring token costs**: Without per-team cost tracking, LLM spend can grow unbounded. Implement budgets and alerts from day one.
3. **Blocking on guardrails for streaming**: Buffering full responses for guardrail checks eliminates streaming benefits. Use async or partial checks.
4. **Over-caching**: Caching with too-low similarity thresholds returns stale or incorrect answers. Tune the threshold carefully and monitor quality.
5. **No request normalization**: Each provider has a slightly different API. Without normalization, clients are still coupled to specific providers.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | 10K req/s, multi-provider, <100ms overhead, PII, cost tracking |
| 3–7 min | Architecture | Unified schema → normalize → guardrails → route → respond |
| 7–11 min | Provider Abstraction | Unified request/response schema, provider adapters, streaming passthrough |
| 11–15 min | Routing & Caching | Rule-based router, semantic cache (Qdrant), circuit breaker failover |
| 15–19 min | Governance | PII detection (regex + NER), guardrails pre/post-flight, team budgets |
| 19–23 min | Scale & Latency | 20 stateless pods, Redis rate limiting, <50ms overhead, 99.99% uptime |
| 23–27 min | Cost Optimization | Prompt caching, batch APIs, model tiering, per-team billing |
| 27–30 min | Evaluation & Monitoring | Provider health dashboards, cost alerts, A/B routing experiments |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the LLM Gateway use a semantic cache with a cosine similarity threshold of 0.95 rather than exact string matching?", "options": ["Exact matching is too slow for 10K req/s", "Semantic caching catches paraphrased queries that convey the same intent, while exact matching only catches identical strings", "Cosine similarity is cheaper to compute than string hashing", "Exact matching cannot work with streaming responses"], "correct": 1, "explanation": "Users often phrase the same question differently (e.g., \"What is the return policy?\" vs \"How do I return an item?\"). A semantic cache using embedding similarity catches these paraphrases, significantly increasing the hit rate beyond what exact matching achieves. The 0.95 threshold is high enough to avoid returning irrelevant cached answers while still capturing meaningful rephrases."}, {"question": "What is the primary risk of applying post-flight guardrails to streaming responses, and what are the two strategies to mitigate it?", "options": ["Guardrails increase token costs; mitigation is to use smaller models and batch processing", "Buffering the full response defeats streaming latency benefits; mitigation is checking only the first 200 tokens or running async retroactive flagging", "Guardrails can cause provider rate limits; mitigation is to reduce request frequency", "Streaming guardrails require GPU inference; mitigation is to use CPU-only models"], "correct": 1, "explanation": "Post-flight guardrails normally require reading the full response before delivering it to the client, which negates the low-latency benefit of streaming. The two mitigation strategies are: (1) check only the first 200 tokens for fast policy violations then stream the rest unchecked, or (2) stream immediately and run an async guardrail check that retroactively flags violations in the observability layer rather than blocking delivery."}, {"question": "Why does the gateway implement a circuit breaker pattern for provider failover rather than simply retrying failed requests?", "options": ["Retrying is not supported by LLM provider APIs", "Repeated retries to a failing provider waste latency budget and can cascade into timeouts across the system", "Circuit breakers are required by SOC2 compliance", "Retrying causes duplicate billing from providers"], "correct": 1, "explanation": "When a provider is experiencing an outage, each retry still consumes time waiting for timeouts before failing. At 10K req/s, this creates a cascading latency problem. A circuit breaker detects consecutive failures (e.g., 5 in 10 seconds) and immediately routes traffic to a healthy provider for a cooldown period, avoiding wasted latency on requests that would likely fail anyway."}, {"question": "In the model router, why is a lightweight DistilBERT classifier used as a tiebreaker rather than the primary routing mechanism?", "options": ["DistilBERT cannot handle more than two provider options", "Rule-based routing is deterministic, auditable, and transparent, while ML routing adds marginal value with opacity and potential drift", "ML classifiers are too slow for real-time routing at 10K req/s", "DistilBERT requires GPU inference which is unavailable at the gateway layer"], "correct": 1, "explanation": "Rule-based routing is transparent, easy to debug, and deterministic — you can always explain why a request was routed to a specific provider. An ML classifier adds complexity, potential model drift, and opacity. It is used only as a tiebreaker when multiple providers satisfy the routing constraints, where its ability to predict quality from prompt features adds marginal but valuable signal without being a single point of failure."}, {"question": "Why does the gateway normalize requests into a unified schema before forwarding to providers?", "options": ["To reduce the number of tokens sent to each provider", "To decouple client applications from provider-specific APIs, enabling provider switching without client changes", "To add encryption to the request payload", "To compress the request for faster network transmission"], "correct": 0, "explanation": "Each LLM provider has a slightly different API schema (message format, parameter names, streaming protocol). By normalizing incoming requests into a unified schema and converting at the edge before forwarding, client applications remain provider-agnostic. This means the gateway can switch providers, add failover, or A/B test without requiring any client-side code changes, which is the core value proposition of an API gateway."}]'></div>

<div class="flashcard-deck" data-deck-id="llm-gateway" data-cards='[{"front": "Why does the LLM Gateway use a semantic cache with cosine similarity threshold of 0.95?", "back": "Semantic caching catches paraphrased queries with the same intent (e.g., 'What is the return policy?' vs 'How do I return an item?'), significantly increasing hit rate over exact matching."}, {"front": "What is the risk of post-flight guardrails on streaming responses and how is it mitigated?", "back": "Buffering the full response defeats streaming latency benefits. Mitigations: check only the first 200 tokens for fast policy violations, or stream immediately with async retroactive flagging."}, {"front": "Why does the gateway implement a circuit breaker pattern for providers?", "back": "If a provider fails 3 times in 10 seconds, the circuit breaker stops routing to it for 30 seconds and automatically fails over to the next-best provider, preventing cascading failures."}, {"front": "How does the gateway handle provider abstraction across different LLM APIs?", "back": "A unified request/response schema provides a single interface regardless of provider. Provider-specific adapters convert to/from native formats at the edge."}, {"front": "What PII detection strategies does the gateway use?", "back": "Regex patterns for structured PII (SSN, email, credit card) and a fine-tuned BERT-NER model for unstructured PII (names, addresses). Detected PII is replaced with type-labeled placeholders."}, {"front": "How does the gateway optimize LLM costs beyond routing?", "back": "Provider-side prompt caching for repeated system prompts (50-90% cost reduction), batch APIs for non-urgent requests (50% cost reduction), and model tiering using cheap models for simple tasks."}]'></div>

