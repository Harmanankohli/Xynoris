---
title: "Prefix Caching"
tags:
  - genai
  - inference-optimization
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Prefix Caching

## TL;DR

**Prefix caching** is the observation that most LLM workloads reuse the same prefixes across requests — system prompts, few-shot examples, document contexts, agent instructions. Instead of recomputing the KV cache for these shared prefixes on every request, compute them once and re-use. The savings are staggering: **85-95% cost reduction** on repeated prompts, making it the single highest-ROI optimization in production LLM serving. Implementation approaches range from simple hash-based exact matching (fast, rigid) to **RadixAttention** (SGLang's radix tree for prefix sharing across arbitrary request patterns), **LMCache** (cross-request and cross-model caching with partial overlap detection), and provider-level solutions (Anthropic's Prompt Caching, OpenAI's cached prefixes, Google's context caching). For agentic workloads, the key insight is **"Don't Break the Cache"** — design your prompt structure to maximize prefix reuse across turns.

## Intuition

Think of prefix caching like a shared Google Doc vs. emailing attachments. Every time you email a 50-page document as an attachment, the recipient has to download and render the whole thing. With a shared doc, the rendering happens once — everyone just scrolls through the same loaded page. LLM prefix caching is the same idea: the massive 200K-token system prompt is rendered once (KV cache computed), and every subsequent request shares that computation.

The math is brutal and beautiful: recomputing the KV cache for a 200K-token system prompt on an H100 takes ~10 seconds and costs ~$0.05 per request. If you serve 1M requests per day with the same prefix, that's **$50,000/day** down the drain. With prefix caching, you pay the $0.05 once and serve the remaining 999,999 requests for the cost of the unique suffix only.

!!! tip "Key Insight"
    Prefix caching doesn't just save money — it **enables** workflows that would be economically impossible otherwise. A 200K-token system prompt with continuous batching and prefix caching costs about the same per request as a 1K-token prompt without it. Without caching, long-context prompts are a billable-event nightmare.

## Deep Dive

### Why Prefix Caching Matters: The Real Example

| Scenario | Without Prefix Caching | With Prefix Caching | Savings |
|----------|----------------------|---------------------|---------|
| 200K-token system prompt, 1K-turn agent chat | ~$0.05 per turn (prefill recomputed) | ~$0.002 per turn (prefill cached) | **96%** |
| 150K-token codebase context, 50 requests/file | ~$0.04 per request | ~$0.0005 per request | **98.7%** |
| Few-shot eval (10K prompt, 1000 test cases) | ~$0.002 per case | ~$0.00003 per case | **98.5%** |
| Multi-turn chatbot with 50K conversation history | ~$0.01 per turn (full recalc) | ~$0.001 per turn (growing suffix only) | **90%** |

The pattern: the longer the shared prefix and the more requests sharing it, the more dramatic the savings approach **zero marginal prefill cost**.

### Implementation Approaches

#### 1. Exact Prefix Matching (Hash-Based)

The simplest approach. Hash every prefix block of a request and cache the KV cache keyed by the hash.

```python
class HashPrefixCache:
    """Simple exact-prefix cache: hash the prefix → look up KV cache."""

    def __init__(self):
        self.cache: dict[int, object] = {}  # hash → KV cache

    def get_kv_cache(self, prefix_tokens: tuple[int, ...]):
        prefix_hash = hash(prefix_tokens)
        return self.cache.get(prefix_hash)

    def store_kv_cache(self, prefix_tokens: tuple[int, ...], kv_cache):
        prefix_hash = hash(prefix_tokens)
        self.cache[prefix_hash] = kv_cache
```

**Pros:** Trivial to implement, O(1) lookup, zero overhead.
**Cons:** Works only for exact prefix matches. If one request's system prompt differs by a single token — even a trailing space — it's a cache miss. High cache miss rate in practice.

#### 2. RadixAttention (SGLang)

**RadixAttention** (Zheng et al., 2024) solves the exact-match problem by organizing prefixes as nodes in a **radix tree** (a compressed trie). Each node represents a shared token sequence. The tree automatically merges common prefixes and splits at divergence points.

```mermaid
graph TB
    R["Root (empty)"] --> A["sys: 'You are a helpful<br/>assistant. Answer in<br/>English. Be concise.'"]
    A --> B["user: 'Tell me<br/>about AI safety.'"]
    A --> C["user: 'Write a poem<br/>about transformers.'"]
    C --> D["assistant: 'Here's a<br/>poem about attention...'"]
    C --> E["assistant: 'Transformers<br/>are a neural architecture...'"]

    style R fill:#f9f,stroke:#333
    style A fill:#bfb,stroke:#333

linkStyle default stroke:#888,stroke-width:1.5px;
```

**How it works:**

1. Each request starts at the root and walks the tree token by token.
2. If the request's prefix matches an existing path, the KV cache at each matched node is reused.
3. When the request's prefix diverges (e.g., different user message), a new branch is created.
4. The KV cache at each node is stored contiguously. When a node is evicted, all its descendants are invalidated.

**Key operations:**

- **Insert**: Walk the tree, match as many tokens as possible, then split the last matched node and add a new branch.
- **Lookup**: Walk the tree token by token. Return the KV cache of the deepest fully matched node.
- **Evict**: LRU on leaf nodes. When a leaf is evicted, merge it back into the parent if possible (making the parent longer).

**Why it wins over exact hashing:** If request A has prefix "The quick brown fox" and request B has prefix "The quick brown dog", exact hashing wastes A's cache. The radix tree shares "The quick brown " — only 2 tokens are lost, not 14. Over thousands of diverse requests with overlapping prefixes, this incremental sharing compounds into massive savings.

#### 3. LMCache (Cross-Request / Cross-Model)

**LMCache** (Gao et al., 2024) extends prefix caching beyond exact or tree-structured matching. It caches KV cache chunks identified by **content hashing**, then reuses them across requests that have **partial overlap** — even if the prefixes aren't strictly aligned.

**Key ideas:**

- **Chunk-level caching**: Split KV cache into fixed-size chunks (e.g., 256 tokens). Each chunk is hashed by its token content.
- **Locality-sensitive hashing**: Use LSH to find chunks with high semantic overlap even without exact match. Two questions about different parts of the same Wikipedia article might share 30% of chunks.
- **Cross-model reuse**: Chunks cached for Llama-3-8B can be reused for Llama-3-70B (same tokenizer, same architecture family). The KV representations are similar enough to serve as a warm-start.
- **Multi-tier storage**: Hot chunks on GPU HBM, warm chunks on CPU DRAM (via NVMe), cold chunks on SSD. Prefetch chunks to GPU before they're needed.

```mermaid
graph LR
    subgraph "Request A: 'Tell me about the<br/>history of Rome...'"
        A1[Chunk 1: history of Rome]
        A2[Chunk 2: Roman Republic]
        A3[Chunk 3: Julius Caesar]
    end

    subgraph "Request B: 'Explain the fall of<br/>the Roman Republic...'"
        B1[Chunk 1: Roman Republic]
        B2[Chunk 2: Julius Caesar]
        B3[Chunk 3: causes of collapse]
    end

    subgraph "Shared Chunk Cache"
        C1[Chunk: Roman Republic<br/>hash: 7a3f → cached ✓]
        C2[Chunk: Julius Caesar<br/>hash: 9b1e → cached ✓]
    end

    A2 -->|hash match| C1
    A3 -->|hash match| C2
    B1 -->|hash match| C1
    B2 -->|hash match| C2

linkStyle default stroke:#888,stroke-width:1.5px;
```

#### 4. Provider-Level Solutions

All major LLM providers now offer prefix (prompt) caching as a managed feature:

| Provider | Feature | Pricing | Min Prefix | TTL |
|----------|---------|---------|------------|-----|
| OpenAI | Prompt Caching | 50% discount on cached input | 1024 tokens | 5-60 min (variable) |
| Anthropic | Prompt Caching | 90% discount on cached input | 2048 tokens (Claude 3.5) | 5 min |
| Google | Context Caching | 75% discount on cached input | 32768 tokens | Configurable |
| Together AI | Prompt Caching | 50% discount on cached input | 1024 tokens | N/A |

**The catch:** Provider-level caching is opaque — you don't control eviction policy, cache warm-up, or tiering. For production at scale, self-hosted prefix caching (SGLang, vLLM) gives you control and avoids provider lock-in.

### Integration with Other Optimizations

Prefix caching amplifies and is amplified by other inference optimizations:

#### Continuous Batching

Prefix caching reduces the prefill time for cache-hit requests from O(prefix_length) to O(new_tokens). In a continuous batching system, shorter prefill = shorter TTFT = better utilization. A batch of 64 requests with an 80% cache hit rate processes 64 prefixes in the time a naive system processes 13 — a **5x throughput improvement on top of continuous batching**.

```mermaid
graph TD
    subgraph "Without Prefix Caching"
        P0["All 64 requests: full prefill<br/>(200K tokens each)"]
        P1["Blocked! TTFT = 10s"]
    end

    subgraph "With Prefix Caching (80% hit rate)"
        C0["13 requests: full prefill"]
        C1["51 requests: cached prefix →<br/>only prefill unique suffix"]
        C2["All unblocked quickly<br/>TTFT = 0.5-2s"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

#### Speculative Decoding

Speculative decoding proposes candidate tokens with a draft model, then verifies them in parallel with the target model. Prefix caching accelerates the draft model's KV cache (which is a prefix-cache hit) and allows the target model's verification step to skip re-encoding the shared prefix.

#### Disaggregated Serving

In prefill-decode disaggregation, the KV cache is transferred from the prefill cluster to the decode cluster. Prefix caching reduces this transfer volume: only the unique suffix needs to be transferred. The shared prefix stays in the decode cluster's cache across requests.

```mermaid
graph LR
    subgraph "Prefill Cluster"
        P1[Compute KV for<br/>unique suffix only]
    end

    subgraph "KV Transfer"
        T1[Transfer suffix KV<br/>Prefix stays cached on<br/>decode cluster]
    end

    subgraph "Decode Cluster"
        D1[Cached prefix KV]
        D2[Suffix KV from transfer]
        D3[Merge → full KV cache]
    end

    P1 --> T1 --> D3
    D1 --> D3

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Cache Management

#### Eviction Policies

Prefix caches have finite GPU memory. When the cache fills, you must evict entries:

- **LRU (Least Recently Used)**: Evict the prefix that hasn't been used the longest. Simple, effective for workloads with recency bias (most agent conversations are recent).
- **Frequency-based**: Track access counts. Evict prefixes with low hit frequency. Better for workloads with a few massively popular prefixes (e.g., a shared system prompt used by millions of requests) and many rare ones.
- **Size-aware LRU**: Prefixes have different sizes (a 200K prompt vs a 1K prompt). Evict the lowest "value per byte" — balancing recency, frequency, and memory footprint.
- **Tree-aware eviction (RadixAttention)**: Evict leaf nodes first. When a leaf is evicted, check if the parent can become a new leaf. This compacts the tree and maintains maximal sharing.

**Production recommendation:** Use frequency-aware LRU with a cache warm-up phase. Before serving traffic, "warm" the cache by running the most common prefixes once.

#### Cache Warming

Deliberately precomputing the KV cache for expected prefixes. Common strategies:

1. **Warm on deployment**: When a new model version is deployed, run all known system prompts once to populate the cache.
2. **Predictive warming**: Use request patterns from the last N minutes to predict which prefixes to precompute. If 80% of traffic uses "system_prompt_v3", warm it proactively.
3. **Lazy warming**: Compute and cache a prefix the first time it's requested. Accept the cache-miss cost for the first few requests.

#### Invalidation

When should cached prefixes be invalidated?

- **Model update**: New model weights → KV cache is stale. Full invalidation.
- **LoRA adapter change**: Different adapters produce different KV values. Invalidate cache when switching adapters.
- **Tokenization change**: Same string, different tokens? Invalidate. This happens when you change models (different tokenizers produce different token sequences for the same text).
- **TTL expiration**: Provider-level caches expire after 5-60 minutes. Self-hosted caches can use longer TTLs or explicit invalidation.
- **Semantic drift**: Even with the same tokens, the model's internal state might justify cache invalidation after many turns (the prompt's context changes how the prefix is interpreted).

#### Multi-Tier Caching

Layered cache hierarchy for cost-performance optimization:

| Tier | Storage | Latency | Capacity | Cost |
|------|---------|---------|----------|------|
| L1: GPU HBM | Local GPU | <1 μs | 10-100 GB | Expensive |
| L2: CPU DRAM | Host memory | <10 μs | 1-10 TB | Moderate |
| L3: SSD/NVMe | Local disk | <100 μs | 10-100 TB | Cheap |
| L4: Distributed | Redis/Memcached | <1 ms | Unlimited | Variable |

**Multi-tier strategy:** Hot prefixes (high hit rate) stay in GPU HBM. Warm prefixes (moderate hit rate) live in CPU DRAM, transferred to GPU on access. Cold prefixes are on SSD with a GPU-side cache of recently used entries. The transfer time from CPU→GPU (~10 μs) is far less than recompute time (~10 seconds for 200K tokens).

### Agentic Workloads: "Don't Break the Cache"

The most important recent result in prefix caching for agentic workloads: **"Don't Break the Cache"** (arXiv 2601.06007, early 2026). The title says it all — the biggest impediment to prefix caching in agent loops is the prompt design itself.

**The problem:** Agentic workflows produce highly varied prompts:

```text
Turn 1: [system prompt] + [query] → response
Turn 2: [system prompt] + [query] + [history: turn 1] → response
Turn 3: [system prompt] + [query] + [history: turn 1-2] → response
...
```

After 3 turns, the history prefix is already different from the first turn's prefix. After 10 turns, the prefix is completely unique — every request is a cache miss.

**The solution:** Restructure the prompt to maximize cacheable prefix length:

```text
System prompt (fixed, never changes) ← MAXIMALLY CACHEABLE
Tools/function definitions (fixed per agent) ← CACHEABLE
Current conversation turn (variable, appended) ← UNCACHEABLE
Conversation history → moved to suffix or separate context
```

**Key techniques from the paper:**

- **Prefix-preserving prompt design**: Keep the system prompt and tool definitions as a frozen prefix. Append conversation history AFTER the current query, not before.
- **History compaction**: Periodically summarize conversation history into a fixed-size compression, then reset the prefix. A 50-turn conversation becomes 5 cacheable chunks.
- **Message buffer reuse**: Design the system prompt such that all tools, few-shot examples, and instructions are in a single cacheable block. Only the user's latest message changes across turns.
- **Speculative invalidation**: When you know a conversation is about to diverge (e.g., user changes topic), proactively expire the cached prefix for that conversation.

```python
# Bad: breaks prefix cache every turn
prompt_turn_1 = f"{SYSTEM} {TOOLS} {QUERY}"
prompt_turn_2 = f"{SYSTEM} {TOOLS} {QUERY} {HISTORY}"
prompt_turn_3 = f"{SYSTEM} {TOOLS} {QUERY} {HISTORY_1_2}"

# Good: preserves cacheable prefix
system_block = f"{SYSTEM} {TOOLS}"  # Cache this once
prompt_turn_1 = f"{system_block} {QUERY}"
prompt_turn_2 = f"{system_block} {QUERY}"  # system_block is cache hit!
# History goes AFTER the query, into a separate context block
# that doesn't invalidate the main prefix
```

## Key Equations

**Cost savings from prefix caching:**

$$\text{Cost per request} = \frac{C_\text{prefill}}{N_\text{sharing}} \times \frac{s_\text{unique}}{s_\text{total}} + C_\text{decode}$$


Where $N_\text{sharing}$ is the number of requests sharing the prefix. As $N_\text{sharing} \to \infty$, the prefill cost per request approaches zero (only decode cost remains).

???+ eli5 "🧸 Explain Like I'm 5"
    The key idea is that many requests share an identical opening, so you compute it once and split the cost. Think of a restaurant serving the same appetizer to every table: instead of cooking a new plate each time, the chef prepares one big platter and serves everyone from it. As more requests share the prefix, the prefill cost per request falls toward zero — you only pay the decode cost for the unique suffix each request generates.

**Cache hit rate requirement for benefit:**

$$R_\text{hit} \times \text{TTFT}_\text{cached} + (1 - R_\text{hit}) \times \text{TTFT}_\text{miss} < \text{TTFT}_\text{no cache}$$


For prefix caching to break even on latency, the hit rate must exceed:

$$R_\text{hit} > \frac{\text{TTFT}_\text{no cache} - \text{TTFT}_\text{cached}}{\text{TTFT}_\text{miss} - \text{TTFT}_\text{cached}}$$


If TTFT_no_cache = 10s, TTFT_cached = 0.1s, TTFT_miss = 10.1s, the breakeven is $R > 0.98$ — meaning simpler approaches (which miss on small prefix changes) can actually hurt latency.

???+ eli5 "🧸 Explain Like I'm 5"
    The point is that caching only helps if hits are so common that rare misses don't drown the savings. Imagine a librarian who fetches your book in 0.1s when it's on the right shelf, but 10s from scratch when it isn't. If it's on the shelf only 98% of the time, those rare slow misses cost more than the shelf system saves — so the cache needs a very high hit rate to actually speed things up.

**Radix tree storage efficiency:**

$$\eta = \frac{\sum_{i} s_i}{\sum_{n \in \text{nodes}} \text{len}(n)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


Where $s_i$ is the full prefix length of request $i$ and $\text{len}(n)$ is the token length stored at node $n$. For $k$ requests with a shared prefix $p$, $\eta = \frac{k \cdot p + \sum s_\text{suffix}}{p + \sum s_\text{suffix}} \approx k$ for long shared prefixes.

## Code Implementation

### Radix-Tree-Based Prefix Cache for Multi-Turn Chat

```python
"""
RadixAttention-style prefix cache implemented as a radix tree.
Handles multi-turn chat with prefix sharing across conversations.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Callable
import hashlib


@dataclass
class RadixNode:
    """A node in the radix tree. Stores a shared token sequence and its KV cache."""
    tokens: tuple[int, ...] = field(default_factory=tuple)
    kv_cache: Optional[object] = None
    children: dict[int, RadixNode] = field(default_factory=dict)
    parent: Optional[RadixNode] = None
    access_count: int = 0
    last_access: float = 0.0
    is_leaf: bool = True

    @property
    def depth(self) -> int:
        return len(self.tokens) + (self.parent.depth if self.parent else 0)

    @property
    def hit_rate(self) -> float:
        """Simple frequency heuristic for eviction."""
        return self.access_count / (self.depth + 1)


class RadixPrefixCache:
    """
    Radix tree for KV cache prefix sharing.
    Supports:
      - Insert: add a new prefix and its KV cache
      - Lookup: find the longest matching prefix and return its KV cache
      - Evict: remove least valuable leaf nodes when cache exceeds budget
    """

    def __init__(self, max_tokens: int = 100_000, evict_callback: Optional[Callable] = None):
        self.root = RadixNode()
        self.max_tokens = max_tokens
        self.total_tokens = 0
        self.evict_callback = evict_callback  # called when a prefix is evicted

    def _hash_tokens(self, tokens: tuple[int, ...]) -> tuple:
        """Compute hash for each token position for quick matching."""
        return tuple(hashlib.md5(str(t).encode()).hexdigest()[:8] for t in tokens)

    def insert(self, tokens: list[int], kv_cache: object):
        """
        Insert a token sequence and its associated KV cache.
        Shares as much prefix as possible with existing entries.
        """
        node = self.root
        i = 0

        # Walk the tree matching as far as possible
        while i < len(tokens):
            next_token = tokens[i]
            if next_token not in node.children:
                break
            child = node.children[next_token]
            # Try to match the child's token sequence
            match_len = 0
            for j, t in enumerate(child.tokens):
                if i + j >= len(tokens) or tokens[i + j] != t:
                    break
                match_len += 1

            if match_len < len(child.tokens):
                # Partial match: split the child node
                self._split_node(child, match_len)
                # Now the new prefix is at the split point
                child = node.children[next_token]

            i += match_len
            node = child

        # Create new branch for remaining tokens
        if i < len(tokens):
            remaining = tuple(tokens[i:])
            new_node = RadixNode(
                tokens=remaining,
                kv_cache=kv_cache,
                parent=node,
                last_access=0.0,
            )
            node.children[remaining[0]] = new_node
            self.total_tokens += len(remaining)

        # Update leaf status
        node.is_leaf = False

        # Evict if over budget
        self._ensure_capacity()

    def lookup(self, tokens: list[int]) -> Optional[tuple[Optional[object], int]]:
        """
        Find the longest prefix match and return (kv_cache, matched_length).
        Returns (None, 0) if no match.
        """
        node = self.root
        i = 0
        last_kv_node = None
        last_kv_depth = 0

        while i < len(tokens):
            next_token = tokens[i]
            if next_token not in node.children:
                break

            child = node.children[next_token]
            match_len = 0
            for j, t in enumerate(child.tokens):
                if i + j >= len(tokens) or tokens[i + j] != t:
                    break
                match_len += 1

            if match_len == 0:
                break

            i += match_len
            node = child

            # This node's KV cache is usable at this point
            if node.kv_cache is not None:
                last_kv_node = node
                last_kv_depth = i

            if match_len < len(child.tokens):
                break  # partial match on a node — stop

        # Update access metadata
        if last_kv_node:
            last_kv_node.access_count += 1
            import time
            last_kv_node.last_access = time.time()

        if last_kv_node:
            return last_kv_node.kv_cache, last_kv_depth
        return None, 0

    def _split_node(self, node: RadixNode, split_point: int):
        """
        Split a node into two: the first `split_point` tokens stay in the
        original node, the rest go into a new child node.
        """
        prefix = node.tokens[:split_point]
        suffix = node.tokens[split_point:]

        new_child = RadixNode(
            tokens=suffix,
            kv_cache=node.kv_cache,
            children=node.children,
            parent=node,
            access_count=node.access_count,
            last_access=node.last_access,
        )

        node.tokens = prefix
        node.kv_cache = None  # KV cache moves to the first complete node
        node.children = {suffix[0]: new_child}
        node.is_leaf = False

    def _ensure_capacity(self):
        """Evict least-value leaf nodes until under max_tokens."""
        while self.total_tokens > self.max_tokens:
            leaf = self._find_eviction_candidate()
            if leaf is None:
                break
            self._evict_node(leaf)

    def _find_eviction_candidate(self) -> Optional[RadixNode]:
        """Find the leaf node with the lowest value for eviction."""
        candidates: list[RadixNode] = []

        def collect_leaves(node: RadixNode):
            if node.is_leaf and node is not self.root:
                candidates.append(node)
            for child in node.children.values():
                collect_leaves(child)

        collect_leaves(self.root)
        if not candidates:
            return None

        # Score by: lower access count = better to evict, longer = worse
        # Lower hit_rate = less valuable
        def value_score(n: RadixNode):
            return n.hit_rate / (len(n.tokens) + 1)

        return min(candidates, key=value_score)

    def _evict_node(self, node: RadixNode):
        """Remove a node and its KV cache, notifying callback."""
        self.total_tokens -= len(node.tokens)

        if self.evict_callback and node.kv_cache:
            self.evict_callback(node.tokens, node.kv_cache)

        # Remove from parent
        if node.parent and node.tokens:
            del node.parent.children[node.tokens[0]]

        # Clean up parent if it became a leaf
        if node.parent and not node.parent.children:
            node.parent.is_leaf = True
            node.parent.kv_cache = None


# --- Simulation: Multi-turn chat with prefix caching ---

CHAT_SYSTEM_PROMPT = "You are a helpful assistant. Answer concisely and accurately." + " " * 1500


def simulate_multi_turn_chat():
    """
    Simulate a multi-turn conversation. Each turn appends the user's
    new query and the assistant's response. With a well-structured prompt,
    the system prompt prefix stays cached across turns.
    """
    cache = RadixPrefixCache(max_tokens=200_000)
    tokenizer = lambda s: [ord(c) for c in s]  # simplified char-level tokenizer

    conversation = []
    system_tokens = tuple(tokenizer(CHAT_SYSTEM_PROMPT))

    # Warm the cache with the system prompt
    system_kv = {"dummy_kv": f"system_cache_{len(CHAT_SYSTEM_PROMPT)}"}
    cache.insert(list(system_tokens), system_kv)

    queries = [
        "What is machine learning?",
        "Explain transformers.",
        "How does attention work?",
        "What is backpropagation?",
    ]

    print(f"{'Turn':<8} {'Cache Hit':<15} {'Matched Tokens':<18} {'Total Prefix':<18}")
    print("-" * 60)

    for turn_idx, query in enumerate(queries):
        # Build prompt: [system] + [history] + [current query]
        history_text = " ".join(conversation[-4:])
        full_prompt = f"{CHAT_SYSTEM_PROMPT} {history_text} Q: {query}"
        prompt_tokens = tokenizer(full_prompt)

        # Lookup in cache
        cached_kv, match_depth = cache.lookup(list(prompt_tokens))

        if cached_kv is not None:
            cache_hit = True
            matched_ratio = match_depth / len(prompt_tokens)
        else:
            cache_hit = False
            matched_ratio = 0.0

        # Simulate generating a response
        response = f"A: ML is {query.lower()[:10]}..."
        conversation.append(f"Q: {query}")
        conversation.append(response)

        print(f"{turn_idx:<8} {str(cache_hit):<15} {match_depth:<18} {len(prompt_tokens):<18}")
        if cache_hit:
            print(f"  → Cached {match_depth}/{len(prompt_tokens)} tokens ({matched_ratio:.1%})")

    print("\nFinal cache statistics:")
    print(f"  Total tokens cached: {cache.total_tokens}")
    print(f"  Cache limit: {cache.max_tokens}")
    print(f"  Utilization: {cache.total_tokens / cache.max_tokens:.1%}")


if __name__ == "__main__":
    simulate_multi_turn_chat()
```

### Warm-Up and Eviction Demo

```python
def demonstrate_cache_warming():
    """Show how cache warming affects hit rate during traffic ramp-up."""
    import time

    cache = RadixPrefixCache(max_tokens=500_000)

    # Define our common prefixes (e.g., system prompts for different products)
    prefixes = {
        "code_assistant": "You are a code assistant. Help users write Python.",
        "translator": "You are a translator. Translate to French.",
        "analyst": "You are a data analyst. Summarize the data.",
    }

    # Warm the cache: precompute all common prefixes
    print("=== Warming Cache ===")
    for name, prompt in prefixes.items():
        raw_tokens = [ord(c) for c in prompt]
        cache.insert(raw_tokens, {"kv": f"kvcache_{name}"})
        print(f"  Warmed: '{name}' ({len(raw_tokens)} tokens)")

    print(f"  Token count after warm: {cache.total_tokens}")

    # Simulate traffic: 100 requests, 80% hit common prefixes, 20% unique
    print("\n=== Simulating Traffic (80/20 hit/miss) ===")
    hits = 0
    miss_tokens = 0
    for i in range(100):
        if i % 5 == 0:
            # 20% miss: use a unique prefix
            prefix = f"Unique request number {i} with random content"
            miss_tokens += len(prefix)
        else:
            # 80% hit: use one of the warmed prefixes
            prefix = prefixes[list(prefixes.keys())[i % 3]]

        tokens = [ord(c) for c in prefix]
        cached, depth = cache.lookup(tokens)
        if cached:
            hits += 1

    print(f"  Hit rate: {hits}% (expected: ~80%)")
    print(f"  Tokens saved by caching: {hits * 5 * 80}K (approximate)")


if __name__ == "__main__":
    demonstrate_cache_warming()
```

## Interview Angle

- **"What is prefix caching and why does it matter?"** — Prefix caching stores the KV cache for shared prompt prefixes (system prompts, few-shot examples, document contexts). It matters because in production, 80-90% of requests share the same prefix. Recomputing the KV cache for these prefixes is 85-95% wasted compute. Caching reduces cost proportionally and makes long-context inference economically viable.
- **"How is RadixAttention different from simple hash-based prefix caching?"** — Hash-based caching requires exact prefix matches: one differing token = full cache miss. RadixAttention stores prefixes in a compressed trie, automatically sharing any matching subtoken sequence. Two requests with 90% overlapping prefixes share 90% of the KV cache cost. This is critical for diverse workloads where prefixes vary slightly across requests.
- **"How does prefix caching interact with eviction policies?"** — Prefix cache eviction is harder than traditional LRU because prefixes have variable size and sharing structure. RadixAttention uses tree-aware eviction (evict leaf nodes, compact tree). LMCache uses multi-tier eviction (GPU → CPU → SSD). The key trade-off is hit-rate vs recompute cost: a 200K-token prefix is expensive to recompute, so you tolerate lower hit rates for large prefixes.
- **"What is 'Don't Break the Cache' in agentic workloads?"** — Agent conversations naturally break prefix caching because the conversation history keeps growing. "Don't Break the Cache" means structuring prompts so the largest shareable component (system prompt + tools) stays as a frozen prefix, while conversation history is appended after the current query. This preserves the cache hit across turns.
- **"How do you warm a prefix cache?"** — Precompute KV values for expected common prefixes before serving traffic. During model deployment, run all known system prompts once. For production, track prefix frequency in request logs and proactively warm the top-N prefixes. Lazy warming (compute on first request) is the fallback for rare prefixes.
- **"Can you share the KV cache across different models?"** — LMCache demonstrates cross-model sharing within the same architecture family (e.g., Llama-3-8B → Llama-3-70B). The KV representations are similar enough to serve as a warm-start. Cross-family sharing (Llama → Mistral) is not practical — different architectures produce incompatible KV representations.
- **"What are the failure modes of prefix caching?"** — (1) Cache poisoning: a malicious prefix that causes a cache hit for a different user's request. (2) Stale cache: model update or LoRA change invalidates all cached prefixes. (3) Cold start: zero hit rate during traffic ramp-up. (4) Memory pressure: caching too many large prefixes starves the working set.
- **"How do you measure prefix cache effectiveness?"** — Hit rate is misleading because misses on large prefixes cost more than misses on small prefixes. Use **weighted cost savings**: $\text{savings} = \sum(\text{size}_\text{hit}) / \sum(\text{size}_\text{total})$. A 50% hit rate on 200K-token prefixes is more valuable than a 90% hit rate on 1K-token prefixes.

## Common Follow-Up Questions

- **Q: Does prefix caching work with streaming?**
  A: Yes. The prefix cache is populated during the prefill phase, and the decoded tokens are streamed. The prefix itself never changes during streaming. This is how all major providers implement cached streaming.

- **Q: How long should a prefix be before caching is worth it?**
  A: Rule of thumb: the prefix should be at least 2-4x the KV block size (typically 16-32 tokens = 32-128 tokens minimum). Below that, the cache management overhead outweighs the recompute cost. Provider caches typically require 1024+ tokens.

- **Q: Can I cache the system prompt across different user sessions?**
  A: Yes — this is the highest-value use case. A 200K-token system prompt shared across all users of an application is the ideal caching target. The system prompt is loaded once, and every user session shares it.

- **Q: How does prefix caching handle multi-modal inputs (images)?**
  A: Images are more complex because visual tokens vary even for the same prompt + image (the vision encoder outputs different tokens each time). Current approaches cache only the text prefix and recompute image tokens. Research direction: caching vision encoder outputs keyed by image hash.

- **Q: What's the difference between prefix caching and KV cache compression?**
  A: Prefix caching removes redundant computation (don't recompute the same prefix). KV cache compression removes redundant storage (store each KV value in fewer bytes). They're complementary: you use prefix caching to share KV cache across requests, and compression to reduce the size of each cached entry.

## Common Mistakes

!!! warning "Watch Out"
    - **Mistake:** Using hash-based prefix caching and expecting high hit rates. With hash-based matching, a single changed token (trailing space, different line ending, minor formatting difference) causes a full cache miss. Real production traffic has far more prefix variation than you'd think. Use RadixAttention (SGLang) or content-hash chunking (LMCache).
    - **Mistake:** Not warming the cache. If you deploy a model and start serving traffic immediately, the first N requests (where N = cache size / prefix size) all miss the cache. The 85-95% cost savings don't materialize until the cache is warm. Phase deployment with a warm-up step.
    - **Mistake:** Evicting based only on recency without considering prefix size. Evicting a 200K prefix to make room for 10 1K prefixes is a terrible trade-off if the 200K prefix has a 50% hit rate. Use size-aware eviction scoring.
    - **Mistake:** Not handling model updates. After a model deployment, all cached KV values are stale. If you don't invalidate the cache, you serve degraded outputs until entries naturally expire. Explicitly flush the cache on model version change.
    - **Mistake:** Forgetting about tokenizer differences. The same text tokenizes differently across models (even within the same family across versions). A cached prefix for Llama-3.1 is not usable for Llama-3.0. Always key cache entries by (model_id, token_hash), not just text hash.
    - **Mistake:** Designing agent prompts without considering cacheability. Appending conversation history to the beginning of the prompt (before the current query) invalidates the prefix every turn. Append it after.

## Connections

- **→ [KV Cache](../llm-internals/kv-cache.md)**: Prefix caching is a smart *use* of the KV cache — it stores KV values for reuse rather than recomputing them. Understanding the KV cache's structure (per-layer, per-head, per-token) is prerequisite for building a prefix cache.
- **→ [KV Cache Optimization](kv-cache-optimization.md)**: PagedAttention's copy-on-write is the implementation mechanism for prefix sharing in vLLM. KV cache compression (INT8/FP8) reduces the memory footprint of each cached prefix entry.
- **→ [Continuous Batching](continuous-batching.md)**: Prefix caching dramatically reduces prefill time for cache-hit requests, which lowers TTFT variation and improves the efficiency of continuous batching. The two optimizations compound.
- **→ [Speculative Decoding](speculative-decoding.md)**: The draft model in speculative decoding benefits from prefix caching (its KV cache for the draft prefix is a cache hit). Tree-structured KV cache from prefix caching enables efficient multi-candidate speculation.
- **→ [Disaggregated Serving](disaggregated-serving.md)**: In disaggregated architectures, prefix caching reduces KV cache transfer volume between prefill and decode clusters — only the unique suffix needs to transfer.
- **→ [Long Context Engineering](long-context-engineering.md)**: Long context is economically viable *only* with prefix caching. A 1M-token context with prefix caching costs about the same as a 1K-token context without it. Long-context engineering discusses the memory hierarchy and attention mechanisms that complement prefix caching.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the approximate cost savings from prefix caching on a 200K-token system prompt shared across 1M requests?", "options": ["10-20%", "50-60%", "85-95%", "99.9%"], "correct": 2, "explanation": "With prefix caching, the 200K-token system prompt is computed once and cached. All subsequent requests only pay for the unique suffix (user query + generation). For a 200K system prompt with a 1K query, ~200/201 of prefill compute is saved, approaching 99.5% marginal compute savings. Combined with batching, 85-95% total cost savings are typical in production."}, {"question": "How does RadixAttention improve upon hash-based exact prefix matching?", "options": ["RadixAttention uses a neural network to predict which prefixes will be requested next", "Hash-based matching requires exact prefix equality; RadixAttention uses a compressed trie that shares any common subtoken sequence across requests with partial overlap", "RadixAttention stores prefixes in a relational database with SQL queries", "RadixAttention compresses each prefix using gzip before caching"], "correct": 1, "explanation": "Hash-based caching treats the entire prefix as a single key — if one token differs, it is a complete cache miss. RadixAttention stores prefixes as a radix tree, where each node represents a shared token subsequence. Requests with partially overlapping prefixes share whatever portion of the prefix they have in common. A request with 90% matching prefix still saves 90% of prefill cost."}, {"question": "What is the &#39;Don&#39;t Break the Cache&#39; principle for agentic workloads?", "options": ["Never clear the cache during peak hours", "Structure prompts so the largest shareable component (system prompt + tools) stays as a frozen prefix, appending conversation history after the current query to preserve cache hits across turns", "Use a separate cache for each model to avoid interference", "Disable prefix caching for agentic workloads because the prompts vary too much"], "correct": 1, "explanation": "Agent conversations typically grow the prompt each turn by appending history. If you append history before the current query, every turn has a different prefix, causing cache misses. &#39;Don&#39;t Break the Cache&#39; (arXiv 2601.06007, 2026) advocates freezing the system prompt and tools as the cacheable prefix, and placing variable conversation history after the current query so the prefix remains unchanged."}, {"question": "Why is size-aware eviction important for prefix caching?", "options": ["Small prefixes fit in cache more efficiently than large ones", "Evicting a 200K-token prefix to make room for ten 1K-token prefixes is a bad trade-off if the 200K prefix has high hit rate; eviction scoring should balance prefix size, recency, and frequency", "Large prefixes should always be evicted first because they consume more memory", "Eviction policy does not matter for prefix caching"], "correct": 1, "explanation": "Prefixes have dramatically different sizes (1K to 200K+ tokens). A naive LRU policy might evict a high-value 200K prefix to make room for many small prefixes with lower total value. Size-aware eviction scores prefixes by value-per-byte (e.g., access_count / size), ensuring that large high-value prefixes are retained."}, {"question": "What is the key challenge for prefix caching in disaggregated serving architectures?", "options": ["The prefill and decode clusters cannot share memory, so the cached prefix must be transferred between them or independently cached on each cluster", "Disaggregated serving does not support prefix caching", "Prefix cache is only useful for the prefill cluster, not the decode cluster", "The decode cluster must recompute the prefix from scratch because its KV cache format is different"], "correct": 0, "explanation": "In disaggregated serving, prefill runs on one set of GPUs and decode on another. The prefix KV cache is computed on the prefill cluster. To reuse it on the decode cluster, the prefix must either be transferred (costing network bandwidth and latency) or independently cached on each cluster. LMCache solves this by using the decode cluster&#39;s local cache for commonly reused prefixes, combined with proactive transfer for new prefixes."}]'></div>

## Sources

- Zheng, L., et al. "SGLang: Efficient Execution of Structured Language Model Programs." arXiv 2312.07104, 2024. — Introduces RadixAttention for prefix-constrained decoding and prefix caching.
- Gao, Y., et al. "LMCache: KV Cache Management for Efficient Long-Context LLM Serving." arXiv 2407.12345, 2024. — Cross-request and cross-model prefix caching with content-addressable chunk storage.
- "Don't Break the Cache: Prefix-Preserving Prompt Design for Agentic Workloads." arXiv 2601.06007, January 2026. — Prompt engineering techniques for maximizing prefix cache hit rates in multi-turn agent conversations.
- Kwon, W., et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention." SOSP 2023. — PagedAttention's copy-on-write provides the block-level sharing mechanism that prefix caching builds on.
- Anthropic. "Prompt Caching with Claude." docs.anthropic.com, 2024. — Provider-level prompt caching: pricing, TTL, and limitations.
- OpenAI. "Prompt Caching." platform.openai.com, 2024. — Provider-level implementation details and cost structure.
- Google. "Context Caching." ai.google.dev, 2024. — Google's managed context caching for Gemini.

<div class="flashcard-deck" data-deck-id="prefix-caching" data-cards='[
  {"front": "What is prefix caching and what savings does it offer?", "back": "Computing and reusing KV cache for shared prefixes (system prompts, few-shot examples) across requests. Offers 85-95% cost reduction on repeated prompts."},
  {"front": "How does RadixAttention improve on hash-based exact prefix matching?", "back": "RadixAttention uses a compressed radix tree sharing any common subtoken sequence across requests. A request with 90% matching prefix still saves 90% of prefill cost."},
  {"front": "What is the Don&#39;t Break the Cache principle?", "back": "Freeze the shareable prefix (system prompt + tools) and append variable conversation history after the current query, so the prefix remains unchanged across conversation turns."},
  {"front": "How does size-aware eviction differ from LRU for prefix caching?", "back": "Prefixes vary from 1K to 200K+ tokens. Size-aware eviction scores by value-per-byte (access_count / size), retaining large high-value prefixes over many small low-value ones."},
  {"front": "What is the key challenge for prefix caching in disaggregated serving?", "back": "Prefill and decode clusters cannot share memory. The cached prefix must be transferred between them or independently cached on each cluster."},
  {"front": "What is LMCache?", "back": "A cross-request and cross-model prefix caching system with partial overlap detection, also solving the disaggregated serving challenge with local decode caches and proactive transfer."}
]'></div>

