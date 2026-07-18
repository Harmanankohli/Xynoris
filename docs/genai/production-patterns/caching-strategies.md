---
title: "Caching Strategies for LLMs"
tags: ["genai", "production", "caching", "semantic-cache", "prefix-caching", "cost-optimization"]
last_reviewed: 2026-07
---

# Caching Strategies for LLMs

## TL;DR

Caching reduces cost and latency by reusing LLM responses for identical or similar inputs. **Exact-match caching** (hash the prompt), **semantic caching** (embedding similarity), and **prefix caching** (KV-cache reuse) are the main strategies, each trading off hit rate vs. correctness. The hard problems are invalidation, non-determinism, and cache poisoning. Always design for correctness first.

---

## Intuition — The Library Analogy

Exact-match caching is like a librarian who remembers the exact question and pulls the same answer. "What's the capital of France?" always gets the same book. Semantic caching is like a librarian who understands that "What's France's capital city?" is the same question — close enough to reuse the answer. Prefix caching is like a librarian who has already read the first 10 chapters of a book (system prompt + context) and only needs to read the new chapter (user query).

The risk: if the context has changed (France had a regime change), the cached answer is wrong. The librarian needs to know when to re-read.

---

## How It Works

### 1. Exact-Match Caching

Hash the full prompt (system + user messages) and cache the response. On identical prompts, return the cached response.

```mermaid
flowchart LR
    A[Request] --> B[Hash Prompt]
    B --> C{Cache Hit?}
    C -->|Yes| D[Return Cached]
    C -->|No| E[Call LLM]
    E --> F[Cache Response]
    F --> G[Return Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

```python
import hashlib
import json

class ExactCache:
    def __init__(self, redis_client):
        self.redis = redis_client
        self.ttl = 3600  # 1 hour

    def _key(self, messages: list, model: str) -> str:
        content = json.dumps({"messages": messages, "model": model}, sort_keys=True)
        return f"llm:exact:{hashlib.sha256(content.encode()).hexdigest()}"

    async def get(self, messages: list, model: str) -> str | None:
        return await self.redis.get(self._key(messages, model))

    async def set(self, messages: list, model: str, response: str):
        await self.redis.set(self._key(messages, model), response, ex=self.ttl)
```

**Hit rate**: Low (5-15%) for conversational queries. High (40-60%) for repeated API calls, batch processing, and eval pipelines.

### 2. Semantic Caching

Embed the user query and find semantically similar cached queries using vector similarity:

```mermaid
flowchart TD
    A[Query] --> B[Embed Query]
    B --> C[Vector Search in Cache]
    C --> D{Similarity > Threshold?}
    D -->|Yes| E[Return Cached Response]
    D -->|No| F[Call LLM]
    F --> G[Embed + Cache Response]
    G --> H[Return Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

```python
import numpy as np
from openai import OpenAI

class SemanticCache:
    def __init__(self, threshold: float = 0.95):
        self.cache: list[tuple[np.ndarray, str]] = []
        self.threshold = threshold
        self.embed_client = OpenAI()

    def _embed(self, text: str) -> np.ndarray:
        response = self.embed_client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return np.array(response.data[0].embedding)

    def get(self, query: str) -> str | None:
        query_emb = self._embed(query)
        best_score = 0
        best_response = None

        for cached_emb, response in self.cache:
            score = np.dot(query_emb, cached_emb) / (
                np.linalg.norm(query_emb) * np.linalg.norm(cached_emb)
            )
            if score > best_score:
                best_score = score
                best_response = response

        return best_response if best_score >= self.threshold else None

    def set(self, query: str, response: str):
        emb = self._embed(query)
        self.cache.append((emb, response))
```

**Hit rate**: High (30-50%) for FAQ-like workflows. Risk: false positives — "How do I reset my password?" and "How do I delete my account?" are semantically similar but contextually different.

### 3. Prefix Caching (Prompt Caching)

Reuse the KV-cache computation for shared prompt prefixes. When many requests share the same system prompt + context, the model only computes the KV-cache for the prefix once:

```mermaid
flowchart LR
    subgraph "Request 1"
        A1[System Prompt + Context] --> B1["KV-Cache: computed"]
        C1[User Query 1] --> D1[Generate]
    end
    subgraph "Request 2"
        A2[System Prompt + Context] --> B2["KV-Cache: reused!"]
        C2[User Query 2] --> D2[Generate]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Provider | Feature | Cost Reduction | Requirements |
|----------|---------|---------------|--------------|
| OpenAI | Prompt Caching | 50% on cached tokens | Auto-caches prefixes ≥1024 tokens |
| Anthropic | Prompt Caching | 90% on cache reads | Explicit `cache_control` breakpoints |
| Google | Context Caching | 75% on cached tokens | Explicit `CachedContent` API |

### 4. Provider-Level Caching

**Anthropic Prompt Caching** (explicit breakpoints):

```python
import anthropic

client = anthropic.Anthropic()

response = client.messages.create(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    system=[{
        "type": "text",
        "text": "You are a helpful assistant with access to a large knowledge base...",
        "cache_control": {"type": "ephemeral"}  # Cache this prefix
    }],
    messages=[{"role": "user", "content": "What is RAG?"}]
)
# Subsequent requests with the same system prompt reuse the cache
# cache_read_input_tokens and cache_creation_input_tokens in usage
```

**OpenAI Prompt Caching** (automatic):

```python
# OpenAI automatically caches prompts with shared prefixes ≥1024 tokens
# No code changes needed — just reuse the same system message
# Check `cached_tokens` in usage.prompt_tokens_details
```

### 5. Cache Key Design

The cache key determines what "sameness" means. Bad keys cause either low hit rates or incorrect cache hits:

| Key Strategy | Hit Rate | Correctness Risk |
|-------------|----------|-----------------|
| Full message hash | Low | None |
| User message only (ignore system) | Medium | High (context ignored) |
| User message + model | Medium | Medium |
| User message + model + system hash | Medium-High | Low |
| Semantic embedding | High | Medium (false positives) |

**Best practice**: Include everything that affects the output — model, system prompt, temperature (if non-zero), tools, and user message. Exclude timestamp, request ID, and other ephemeral fields.

### 6. Invalidation Strategies

```python
class CacheInvalidator:
    def __init__(self):
        self.strategies = {
            "ttl": self.ttl_based,
            "version": self.version_based,
            "event": self.event_based,
        }

    def ttl_based(self, key: str, ttl_seconds: int = 3600):
        """Expire after fixed time. Simple but may serve stale data."""
        return {"ttl": ttl_seconds}

    def version_based(self, key: str, prompt_version: str):
        """Invalidate when prompt template changes."""
        return {"key": f"{key}:v{prompt_version}", "invalidate_on_version_change": True}

    def event_based(self, key: str, event_source: str):
        """Invalidate on external events (data update, config change)."""
        return {"invalidate_on": event_source}
```

---

## Key Equations

**Cost savings from caching** — if the cache hit rate is $h$ and the cost per LLM call is $C$:

$$\text{Savings} = h \cdot C \cdot N$$


???+ eli5 "🧸 Explain Like I'm 5"
    A cache hit lets you skip a paid LLM call, so the savings scale with how often that happens. Think of a coffee shop loyalty card: if 40% of customers (h = 0.4) get a free refill because they ordered the same drink yesterday (a cache hit), and each coffee costs 0.01 to brew (C), you save that 0.01 each time. Multiply by N = 1,000,000 orders and you save 4,000. Here h is the hit rate, C the cost of one skipped call, and N total requests — a bigger hit rate or cheaper model means more savings.

where $N$ is total requests. With $h = 0.4$ and $C = \$0.01$: $4,000 saved per 1M requests.

**Semantic cache false positive rate** — if the similarity threshold is $\tau$ and the embedding space has a false positive distribution:

$$\text{FPR}(\tau) = P(\text{sim}(q_1, q_2) > \tau \mid q_1 \neq q_2 \text{ semantically})$$


Typical: $\tau = 0.95$ gives FPR ≈ 2-5%. $\tau = 0.90$ gives FPR ≈ 10-15%. Tune based on your error tolerance.

**Prefix caching efficiency** — if the shared prefix is $P$ tokens and the unique suffix is $S$ tokens:

$$\text{Cost with cache} = P \cdot c_{\text{cached}} + S \cdot c_{\text{full}}$$

Without caching, the full sequence is re-computed at the full rate.

$$\text{Cost without cache} = (P + S) \cdot c_{\text{full}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Without caching, every request pays the full per-token rate for all input tokens: P prefix
    tokens + S new tokens, each at c_full. With prompt caching, the P prefix tokens are read
    from cache at a much lower rate c_cached (typically 10% of c_full), while only the S new
    tokens pay full price. The savings = P×(c_full - c_cached). With Anthropic pricing (c_cached
    = 0.1×c_full), a 90% prefix (P = 0.9×(P+S)) saves 81% of total input cost. The longer your
    shared system prompt or few-shot examples, the bigger the win.

With Anthropic's pricing ($c_{\text{cached}} = 0.1 \cdot c_{\text{full}}$): a 90% prefix saves 81% of input cost.

---

## Code Implementation

### Multi-Layer Cache

```python
import hashlib
import json
import time
from typing import Optional

class LLMLayeredCache:
    """Two-layer cache: exact-match first, then semantic."""

    def __init__(self, redis_client, embedding_cache, semantic_threshold=0.95):
        self.redis = redis_client
        self.semantic = embedding_cache
        self.threshold = semantic_threshold

    async def get(self, messages: list, model: str) -> Optional[dict]:
        # Layer 1: Exact match
        exact_key = self._exact_key(messages, model)
        cached = await self.redis.get(exact_key)
        if cached:
            return {"response": json.loads(cached), "source": "exact_cache", "similarity": 1.0}

        # Layer 2: Semantic match
        query = self._extract_user_query(messages)
        semantic_result = await self.semantic.search(query, threshold=self.threshold)
        if semantic_result:
            return {"response": semantic_result["response"], "source": "semantic_cache",
                    "similarity": semantic_result["similarity"]}

        return None

    async def set(self, messages: list, model: str, response: str):
        # Store in exact cache
        exact_key = self._exact_key(messages, model)
        await self.redis.set(exact_key, json.dumps(response), ex=3600)

        # Store in semantic cache
        query = self._extract_user_query(messages)
        await self.semantic.store(query, response)

    def _exact_key(self, messages: list, model: str) -> str:
        content = json.dumps({"messages": messages, "model": model}, sort_keys=True)
        return f"llm:exact:{hashlib.sha256(content.encode()).hexdigest()}"

    def _extract_user_query(self, messages: list) -> str:
        for msg in reversed(messages):
            if msg["role"] == "user":
                return msg["content"]
        return ""
```

### Cache Metrics & Monitoring

```python
from dataclasses import dataclass, field
from collections import defaultdict

@dataclass
class CacheMetrics:
    hits: int = 0
    misses: int = 0
    exact_hits: int = 0
    semantic_hits: int = 0
    false_positives: int = 0  # User rejected cached response
    cost_saved: float = 0.0
    latency_saved_ms: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0

    @property
    def false_positive_rate(self) -> float:
        return self.false_positives / self.hits if self.hits > 0 else 0

    def record_hit(self, source: str, cost: float, latency_ms: float):
        self.hits += 1
        if source == "exact_cache":
            self.exact_hits += 1
        else:
            self.semantic_hits += 1
        self.cost_saved += cost
        self.latency_saved_ms += latency_ms

    def record_miss(self):
        self.misses += 1

    def record_false_positive(self):
        self.false_positives += 1
```

### Anthropic Prompt Caching with Monitoring

```python
import anthropic

class CachedAnthropicClient:
    def __init__(self):
        self.client = anthropic.Anthropic()
        self.metrics = {"cache_reads": 0, "cache_writes": 0, "total_input_tokens": 0,
                        "cached_tokens": 0}

    def call_with_cache(self, system_prompt: str, user_message: str) -> str:
        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            system=[{
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"}
            }],
            messages=[{"role": "user", "content": user_message}]
        )

        usage = response.usage
        self.metrics["total_input_tokens"] += usage.input_tokens
        if hasattr(usage, "cache_read_input_tokens"):
            self.metrics["cached_tokens"] += usage.cache_read_input_tokens
            self.metrics["cache_reads"] += 1
        if hasattr(usage, "cache_creation_input_tokens"):
            self.metrics["cache_writes"] += 1

        return response.content[0].text

    def cache_hit_rate(self) -> float:
        if self.metrics["total_input_tokens"] == 0:
            return 0
        return self.metrics["cached_tokens"] / self.metrics["total_input_tokens"]
```

---

## Interview Angle

**Q: When should you use semantic caching vs exact-match caching?**

A: Exact-match when queries are deterministic and repeated (batch processing, eval pipelines, API integrations with fixed prompts). Semantic caching when queries vary in wording but have similar intent (customer support FAQ, search). Semantic caching has higher hit rate but risk of false positives — "How do I cancel?" vs "How do I upgrade?" look similar but have different answers. Always combine with a confidence threshold and user feedback loop.

**Q: What's the risk of caching LLM responses?**

A: Three risks. (1) **Staleness**: cached answers reflect outdated context. (2) **Non-determinism**: the same prompt can produce different responses (temperature > 0, model updates). Cache only with temperature=0. (3) **Cache poisoning**: adversarial inputs that match the cache key but expect different outputs. Mitigate with TTL, version-stamped keys, and event-driven invalidation.

**Q: How does prefix caching differ from response caching?**

A: Response caching stores the final text output — skip the entire LLM call. Prefix caching stores the KV-cache for shared prompt prefixes — still call the model, but skip recomputing the prefix. Prefix caching doesn't help with repeated queries (different user messages), but it helps with long shared contexts (system prompts, RAG context). They're complementary: response cache for identical queries, prefix cache for shared context.

**Q: How do you invalidate caches when your knowledge base updates?**

A: Version-stamp your cache keys with the knowledge base version. When the KB updates, increment the version — all old cache entries become misses naturally (different key). For semantic caches, you may need to explicitly evict entries whose source documents have changed. Event-driven invalidation: publish a "KB updated" event, cache subscriber evicts affected entries.

---

## Common Follow-Up Questions

1. **Should you cache streaming responses?**

   Cache the assembled full response after the stream completes. Serve the cached response as a non-streaming response, or re-stream the cached text character by character for consistent UX.

2. **How do you handle cache for tool-using agents?**

   Cache the full agent trajectory (tool calls + results + final response). But tool results may be time-sensitive (stock prices, weather). TTL must account for data freshness, not just prompt identity.

3. **What about multi-turn conversations?**

   Cache the full message history as the key. But history grows with each turn, reducing hit rate. Alternative: cache per-turn (user message + relevant context summary), not the full history.

4. **How do you measure cache correctness?**

   Run a sample of cache hits through the LLM and compare. If the fresh response differs significantly from the cached one, it's a false positive. Track false positive rate over time.

5. **Can you cache across users?**

   Yes, if the query is user-independent (general knowledge questions). No, if the system prompt includes user-specific context (personalization, user history). Hash only the user-independent parts for the cache key.

---

## Common Mistakes

- **Caching with temperature > 0**: Non-deterministic outputs make cache responses unreliable. Always use temperature=0 when caching. If you need creativity, cache the deterministic part (tool results, retrieval) and regenerate the creative part.
- **Ignoring cache invalidation**: "There are only two hard things in computer science..." TTL alone is insufficient. Combine TTL with version-based and event-driven invalidation.
- **Semantic cache threshold too low**: A 0.85 similarity threshold catches more hits but also more false positives. Start at 0.95, lower gradually while monitoring false positive rate.
- **Not monitoring cache hit rates**: If hit rate drops below 10%, the cache overhead (embedding computation, storage) may exceed savings. Monitor and adjust.
- **Caching PII-containing responses**: Cached responses with personal data create compliance risks (GDPR right to deletion). Ensure cache eviction respects data deletion requests.
- **Cache stampede on invalidation**: When a popular cache entry expires, many concurrent requests hit the LLM simultaneously. Use stale-while-revalidate or lock-based cache refresh.

---

## Connections

- **Model Routing**: Route cheap queries to cheap models, cache the results. A cached GPT-4o-mini response is cheaper than a fresh GPT-4o-mini call. Combine routing + caching for maximum savings.
- **Streaming Architecture**: Cache the assembled response, not individual stream chunks. When serving a cached response, decide whether to stream it or return it in batch.
- **LLM Observability**: Track cache hit rate, false positive rate, cost savings, and latency reduction as key observability metrics. Cache metrics are a core part of LLM cost dashboards.
- **Structured Output**: Cached structured outputs are guaranteed to parse correctly (they already did once). This makes structured output caching especially reliable.
- **Prompt Engineering**: Prompt design affects cacheability. Stable, version-stamped system prompts maximize prefix cache hits. Avoid prompts with dynamic timestamps or request IDs that break cache keys.
- **→ [Streaming / Real-Time RAG](../rag/streaming-real-time-rag.md)**: TTL-based and event-driven cache invalidation for RAG systems with dynamic data. Hot/cold cache architectures for time-sensitive content.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the typical hit rate for exact-match caching on conversational queries?", "options": ["40-60%", "5-15%", "80-90%", "It depends entirely on the model used"], "correct": 1, "explanation": "Exact-match caching requires the full prompt to be identical (system + user messages). For conversational queries where users phrase things differently each time, hit rates are low at 5-15%. It works much better for repeated API calls, batch processing, and eval pipelines with deterministic inputs."}, {"question": "What is the biggest risk of semantic caching for LLM responses?", "options": ["It is too slow due to embedding computation", "False positives where semantically similar but contextually different queries receive incorrect cached answers", "It requires a vector database that adds operational complexity", "It only works with temperature=0"], "correct": 1, "explanation": "Semantic caching matches queries by embedding similarity, but semantically similar queries can have very different correct answers. For example, \"How do I cancel my account?\" and \"How do I upgrade my account?\" are similar in embedding space but require completely different responses. Always monitor false positive rates."}, {"question": "How does prefix caching differ from response caching?", "options": ["Prefix caching stores the final text output; response caching stores the KV-cache", "Prefix caching reuses the KV-cache for shared prompt prefixes so the model skips recomputing the prefix; response caching skips the entire LLM call", "They are identical techniques with different names", "Prefix caching only works with Anthropic; response caching works with all providers"], "correct": 1, "explanation": "Response caching stores the final text output and skips the entire LLM call on cache hit. Prefix caching stores the KV-cache for shared prompt prefixes - the model is still called but skips recomputing the expensive prefix. They are complementary: response cache for identical queries, prefix cache for shared context."}, {"question": "Why should you avoid caching LLM responses when temperature is greater than 0?", "options": ["Higher temperatures use more tokens, making caching less efficient", "Non-deterministic outputs make cached responses unreliable since the same prompt could produce different valid answers", "Temperature above 0 disables the caching mechanism in most providers", "Caching with temperature > 0 causes cache stampedes"], "correct": 1, "explanation": "With temperature > 0, the same prompt can produce different responses across calls. A cached response is just one of many possible outputs and may not match what a fresh call would produce. Always use temperature=0 when caching to ensure deterministic, reproducible outputs."}, {"question": "How should you invalidate caches when your knowledge base is updated?", "options": ["Delete the entire cache and start fresh", "Version-stamp cache keys with the KB version so old entries become misses naturally without explicit deletion", "Set a very short TTL (under 1 minute) on all cache entries", "Cache invalidation is not necessary for LLM systems"], "correct": 1, "explanation": "Version-stamping cache keys with the knowledge base version is the cleanest approach. When the KB updates, increment the version - all old cache entries naturally become misses because the key changes. This avoids the complexity of identifying and evicting specific affected entries while ensuring no stale data is served."}]'></div>

<div class="flashcard-deck" data-deck-id="caching-strategies" data-cards='[{"front": "What are the three main LLM caching strategies?", "back": "Exact-match caching (hash the full prompt), semantic caching (embedding similarity), and prefix caching (reuse KV-cache for shared prompt prefixes). Each trades off hit rate vs. correctness."}, {"front": "What hit rate does exact-match caching achieve?", "back": "5-15% for conversational queries (users phrase things differently), 40-60% for repeated API calls, batch processing, and eval pipelines with deterministic inputs."}, {"front": "What is the biggest risk of semantic caching?", "back": "False positives — semantically similar queries can have very different correct answers. Example: How do I cancel? vs How do I upgrade? are similar in embedding space."}, {"front": "What is the risk of caching with temperature > 0?", "back": "Non-deterministic outputs make cached responses unreliable. Always use temperature=0 when caching. If you need creativity, cache the deterministic part and regenerate the creative part."}, {"front": "What are the three cache invalidation strategies?", "back": "TTL-based (expire after fixed time), version-based (invalidate when prompt template changes), and event-based (invalidate on external events like data updates or config changes)."}, {"front": "What is cache stampede and how do you mitigate it?", "back": "When a popular cache entry expires, many concurrent requests hit the LLM simultaneously. Mitigate with stale-while-revalidate or lock-based cache refresh."}]'></div>


