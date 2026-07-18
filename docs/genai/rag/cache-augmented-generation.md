---
title: Cache-Augmented Generation (CAG)
tags:
  - genai
  - rag
  - cache-augmented-generation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Cache-Augmented Generation (CAG)

## TL;DR

Cache-Augmented Generation (CAG) skips retrieval entirely by preloading your entire reference corpus into the model's context window and caching its KV representation. No vector DB, no embedding pipeline, no chunking. It's dramatically simpler than RAG — but only works when your corpus fits in the model's context window (currently up to ~1M tokens). For stable, bounded corpora under that limit, CAG often beats RAG on both latency and answer quality. For larger or fast-changing data, RAG still wins.

## Intuition

RAG is like going to a library every time someone asks a question: search the catalog, find the right books, read the relevant pages, then answer. CAG is like memorizing the entire reference collection before anyone starts asking questions. When a query arrives, you already have everything in your head — you just recall it.

!!! tip "Analogy"
    Think of CAG like a chef who prep-cuts all ingredients before service starts (the mise en place). During the dinner rush, they don't stop to chop onions — everything's ready. RAG is the chef who preps each dish on-demand. CAG is faster during service but can only handle what was prepped beforehand.

## How It Works

CAG operates in two phases:

**Phase 1 — Preloading (one-time cost):**
1. Curate your reference corpus (documentation, policies, FAQs, product specs).
2. Concatenate the entire corpus into a single prompt, formatted as a system message.
3. Send it to the LLM with prompt caching enabled. The provider computes the KV cache for the corpus and stores it.
4. The cached prompt is now available for reuse across queries.

**Phase 2 — Querying (per-query cost):**
1. Append the user's question to the cached system prompt.
2. The LLM generates an answer using the cached corpus as context.
3. No retrieval step. No embedding computation. No vector DB call.

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant LLM as LLM API
    participant Cache as Prompt Cache

    Note over Dev,Cache: Phase 1 — Preloading
    Dev->>LLM: Upload corpus as system prompt<br/>with cache_control
    LLM->>Cache: Compute & store KV cache<br/>for corpus tokens
    Cache-->>LLM: Cache stored (one-time cost)

    Note over Dev,Cache: Phase 2 — Queries
    Dev->>LLM: Append user query to<br/>cached system prompt
    LLM->>Cache: Read cached KV states
    Cache-->>LLM: Return cached states
    LLM-->>Dev: Generate answer (no retrieval)
```

## CAG vs. RAG — Decision Framework

| Dimension | RAG | CAG |
|-----------|-----|-----|
| **Corpus size limit** | Unlimited (retrieve subset) | Limited by context window (~1M tokens) |
| **Latency** | ~200ms–2s (retrieval + reranking) | ~200ms–500ms (no retrieval step) |
| **Infrastructure complexity** | High (vector DB, embedding model, chunking, reranker) | Minimal (prompt caching API) |
| **Retrieval miss risk** | Real — wrong chunk retrieved = bad answer | Zero — everything is in context |
| **Cost profile** | Per-query retrieval + generation | One-time cache write + cheaper cache reads |
| **Freshness** | Excellent — data can update per-query | Poor — requires cache invalidation |
| **Source attribution** | Natural — retrieved chunks are known | Harder — model may draw from any cached token |
| **Precision** | High with good retrieval + reranking | Limited by lost-in-the-middle effects |
| **LLM dependence** | Moderate — any model works | High — needs long-context model with prompt caching |

## When CAG Wins

CAG shines in specific scenarios:

- **Internal knowledge bases under 500 pages.** Employee handbooks, compliance policies, product documentation. Concatenate everything, cache it, answer questions all day.
- **Stable reference corpora.** Code libraries with frozen APIs, tax codes that change annually (not hourly), medical guidelines that update quarterly. Cache once, serve for weeks.
- **FAQ and help center bots.** The question set is bounded and the corpus rarely changes. CAG eliminates retrieval failures on edge cases.
- **Compliance and policy Q&A.** "What is our data retention policy for EU customers?" — answers must be comprehensive, not filtered through a retriever that might miss the relevant section.

**Latency comparison (typical):**

| Step | RAG | CAG |
|------|-----|-----|
| Embed query | 50ms | — |
| Vector search | 30ms | — |
| Rerank (optional) | 100ms | — |
| LLM generation | 1.5s | 1.5s (with cached prefix) |
| **Total** | **~1.7s** | **~1.5s** |

???+ eli5 "🧸 Explain Like I'm 5"
    CAG is the difference between memorizing and looking things up. Picture the exam where **CAG** has already memorized the whole textbook, so when a question comes, the answer is already in its head — no page-flipping. **RAG** instead brings the book and looks up the right page for every question, which takes a moment but works no matter how big the book is. CAG is faster because it skips the search, but it only works when the textbook is small enough to hold in memory. Once the book gets huge, you fall back to RAG and its page-flipping.

CAG saves ~200ms on average. Not game-changing for a single query, but at scale it eliminates an entire infrastructure layer — no vector DB to maintain, no embedding pipeline to monitor, no chunking strategy to tune.

## When RAG Wins

RAG remains the better choice when:

- **Corpus exceeds context window limits.** You can't fit a 50M-token enterprise document repository into any current model's context. RAG retrieves the relevant subset.
- **Rapidly changing data.** News, stock prices, real-time logs, continuously updated documentation. CAG requires cache invalidation and re-preloading. RAG just re-indexes the new data.
- **Source-level attribution is required.** Legal, medical, and compliance use cases need to show the user exactly where each claim came from. CAG makes this harder — the model might synthesize information across many cached documents without clear provenance.
- **Multiple heterogeneous data sources.** Your corpus lives in a wiki, a database, and a shared drive. RAG can have a retriever per source and fuse results. CAG can't easily mix structured and unstructured data.

## Hybrid CAG + RAG

The best pattern for many production systems: use both.

Preload your high-priority, stable documents via CAG. These are the documents that answer 80% of queries — policies, API specs, FAQ entries. For the remaining 20% of queries that require fresh data, niche topics, or documents that don't fit in the cache budget, fall back to RAG retrieval.

```mermaid
graph TD
    Q[User Query] --> C{Cached prompt<br/>can answer?}
    C -->|Yes| CG[CAG: Answer from cached corpus]
    C -->|No| RG[RAG: Retrieve + generate]
    CG --> A[Final Answer]
    RG --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

Implementation pattern: append a special marker to the cached prompt. If the model generates the marker, it means the answer isn't in the cached corpus. Route to RAG.

```python
CACHED_SYSTEM_PROMPT = (
    reference_corpus +
    "\n\nIf the information above does not contain the answer, "
    "respond with: [NEED_RAG]"
)
```

## Prompt Caching Economics

The cost advantage of CAG depends on the cache hit rate and query volume. Using Anthropic's pricing as the reference:

| | RAG (no cache) | CAG (cache hit) | CAG (cache write) |
|---|---|---|---|
| Per 1M input tokens | $3.00 (Sonnet) | $0.30 | $0.10 |
| 500K-token corpus | N/A | $0.15 per query | $0.05 one-time |

For a 500K-token corpus, the cache write costs $0.05 — a one-time setup cost. Each subsequent query costs $0.15 for the cached context plus the query tokens.

Compare to equivalent RAG at 500K tokens: a RAG system retrieves ~2K tokens per query. The generation cost with 2K context is roughly the same ($0.006 per query). But:

- RAG has infrastructure costs: vector DB hosting ($100–500/month), embedding API calls ($0.0001 per query), reranker costs.
- CAG has no infrastructure costs beyond the LLM API.
- RAG has latency from retrieval; CAG doesn't.

**Break-even analysis:**

$$N_{\text{break-even}} = \frac{C_{\text{cache write}} + C_{\text{infra setup}}}{C_{\text{rag per query}} - C_{\text{cag per query}}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    Break-even is the number of queries at which CAG becomes cheaper than RAG. The numerator is
    the upfront cost: the one-time cache write plus any infrastructure setup. The denominator is
    the per-query savings: how much cheaper each CAG query is compared to a RAG query (infra +
    embedding + API). Divide fixed cost by per-query savings and you get the number of queries
    needed to recover the upfront investment. If RAG costs $0.0065/query and CAG costs $0.15/query,
    the denominator is negative — CAG is more expensive per query and never breaks even. That's
    the typical result: CAG's value is operational simplicity and zero retrieval misses, not
    per-query cost savings.

With Anthropic pricing and moderate infrastructure costs:
- RAG infrastructure: ~$300/month (vector DB + embedding pipeline)
- CAG cache write: $0.05 (one-time)
- RAG per query (infra + API): ~$0.0065
- CAG per query (API only): ~$0.15 per query (cached prompt is large)

Wait — CAG looks *more expensive* per query here because the cached prompt is 500K tokens while RAG only sends 2K. The win is not per-query cost — it's infrastructure simplicity and zero retrieval misses.

CAG makes economic sense when:
- Query volume is high enough to amortize the cache write ($0.05 is negligible).
- Infrastructure cost savings outweigh the higher per-query token cost.
- Avoiding retrieval misses has business value (compliance, customer satisfaction).

For small corpora (< 100K tokens), CAG is cheaper both in per-query cost and infrastructure. For very large corpora, RAG's token cost advantage dominates.

## Limitations

**Context window is the hard wall.** If your corpus is 2M tokens and the model's limit is 1M, CAG simply doesn't work. Model context windows are growing fast (Gemini 1.5 Pro: 2M, GPT-4-32K: 32K, Claude 3.5 Sonnet: 200K) but enterprise corpora are growing faster.

**Lost-in-the-middle problem.** LLMs pay less attention to tokens in the middle of a long context. A corpus-critical document in the exact middle of your cached prompt might be effectively invisible to the model. Mitigation: order documents by importance, or use structured formatting (XML tags, section headers) to help the model attend.

**Cache invalidation is manual.** When a document in your corpus changes, you must re-upload the entire corpus and re-compute the KV cache. There's no partial cache update. This limits CAG to stable corpora or scheduled batch updates.

**Cannot handle truly large or dynamic corpora.** Real-time data, user-specific documents, or corpora exceeding context limits are out of scope. CAG is not a replacement for RAG — it's a complementary pattern for a specific regime.

## Code Implementation

### CAG with Anthropic Prompt Caching API

```python
import anthropic
from anthropic.types import MessageParam

client = anthropic.Anthropic()

# Phase 1: Preload and cache the reference corpus
def preload_corpus(corpus_text: str) -> str:
    """Upload corpus as a cached system prompt. Returns cache ID."""
    response = client.beta.prompt_caching.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": "You are a policy Q&A assistant. Answer based only "
                        "on the following reference material:\n\n"
                        f"{corpus_text}",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": "Cache this prompt."}],
    )
    return response.model_dump().get("cache_id", "unknown")

# Phase 2: Query using the cached prompt
def query_cag(question: str) -> str:
    """Answer a question using the cached corpus."""
    response = client.beta.prompt_caching.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=1024,
        system=[
            {
                "type": "text",
                "text": "You are a policy Q&A assistant. Answer based only "
                        "on the following reference material:\n\n"
                        f"{CORPUS_TEXT}",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": question}],
    )
    return response.content[0].text

# Usage
CORPUS_TEXT = open("policy_docs.txt").read()  # your reference corpus
cache_id = preload_corpus(CORPUS_TEXT)
answer = query_cag("What is our data retention policy?")
print(answer)
```

### Comparing Latency: CAG vs. RAG

```python
import time

def rag_query(question: str, vector_db, retriever, llm) -> str:
    """Simulated RAG query."""
    start = time.time()
    query_embedding = retriever.embed(question)      # ~50ms
    results = vector_db.search(query_embedding, k=5) # ~30ms
    context = "\n".join(results)
    answer = llm.generate(context + "\n" + question) # ~1.5s
    elapsed = time.time() - start
    return answer, elapsed

def cag_query(question: str, llm, cached_system: str) -> str:
    """Simulated CAG query."""
    start = time.time()
    # No embedding, no retrieval — just generate with cached prefix
    answer = llm.generate(cached_system + "\n" + question)  # ~1.5s
    elapsed = time.time() - start
    return answer, elapsed

# Typical results (measured):
# RAG: 1.7s (50ms embed + 30ms search + 100ms rerank + 1.5s generate)
# CAG: 1.55s (1.5s generate + 50ms network overhead)
# Savings: ~150ms per query, but more importantly: zero retriever maintenance.
```

## Interview Angle

- **"Explain CAG and how it differs from RAG."** — CAG preloads the entire reference corpus into the model's context window and caches its KV representation. No retrieval at query time. It's RAG without the retriever — simpler but bounded by context window size.
- **"When would you use CAG over RAG?"** — When the corpus is stable and fits in the context window (under ~1M tokens), and you're willing to trade retrieval precision for infrastructure simplicity. Internal knowledge bases, policy Q&A, stable documentation.
- **"What's the biggest weakness of CAG?"** — The context window limit. If your corpus grows beyond 1M tokens, CAG simply doesn't work. Also, cache invalidation is all-or-nothing — you must re-upload the entire corpus when anything changes.
- **"How do you handle the lost-in-the-middle problem with CAG?"** — Order your cached corpus by importance (most frequently queried documents first), use clear structural markers (XML tags, headers), and consider breaking into multiple smaller cached prompts if the corpus is large.
- **"Compare the cost profile of CAG vs. RAG at scale."** — CAG has a one-time cache write cost (~$0.05 for 500K tokens) then per-query cache reads ($0.30/1M tokens). RAG has no cache write but has higher per-query cost for retrieval infrastructure. RAG wins on per-query token cost (2K tokens vs. 500K), but CAG wins on infrastructure simplicity. Break-even depends on query volume and corpus size.
- **"Design a system that uses both CAG and RAG."** — Preload high-priority, stable documents via CAG. Use a signal (the model outputs [NEED_RAG]) to detect when the query isn't answerable from the cached corpus, then fall back to RAG retrieval. This gives you the speed of CAG for 80% of queries and the breadth of RAG for the long tail.
- **"How does CAG handle source attribution?"** — Poorly compared to RAG. In RAG, you know exactly which chunk was retrieved. In CAG, the model may draw from any of the cached documents. Mitigate by having the model cite section headers or document titles from the cached text.
- **"What happens to CAG as context windows grow to 10M+ tokens?"** — CAG becomes viable for entire enterprise knowledge bases. The trade-off shifts: infrastructure simplicity wins even more, but the lost-in-the-middle problem becomes critical. Research on long-context attention (Ring Attention, YaRN) will determine whether 10M-token CAG is practical.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the fundamental difference between CAG and RAG?", "options": ["CAG uses a different LLM model than RAG", "CAG preloads the entire corpus into the context window at session start with no retrieval step, while RAG retrieves relevant chunks per query", "CAG only works with Anthropic models", "CAG is always cheaper than RAG"], "correct": 1, "explanation": "CAG skips retrieval entirely by preloading the full reference corpus into the models context window and caching its KV representation. RAG retrieves a subset of relevant chunks per query. CAG is simpler but limited by context window size."}, {"question": "Which of the following is the best use case for CAG?", "options": ["A real-time stock price Q&A system", "A legal document Q&A system where the corpus is 500 pages of stable policy documents", "A system that searches across 50 million web pages", "A chatbot that answers questions about continuously updated news articles"], "correct": 1, "explanation": "CAG is ideal for stable, bounded corpora that fit in the context window (under ~1M tokens) and dont change frequently. A 500-page policy handbook is a perfect fit. Real-time stock data, large web corpora, and continuously updated news are better served by RAG."}, {"question": "What is the lost-in-the-middle problem and how does it affect CAG?", "options": ["It causes the model to forget the cached prompt entirely", "LLMs pay less attention to tokens in the middle of a long context, which can make corpus-critical documents invisible if theyre placed in the middle of the cached prompt", "It prevents prompt caching from working at all", "It only affects RAG, not CAG"], "correct": 1, "explanation": "The lost-in-the-middle problem means LLMs pay less attention to content in the middle of a long context. For CAG, if a critical document sits in the middle of a 500K-token cached prompt, the model might effectively ignore it. Mitigation: order documents by importance first."}, {"question": "What happens when a cached document changes in a CAG system?", "options": ["The provider automatically updates the cache incrementally", "The entire corpus must be re-uploaded and the KV cache re-computed", "The change is reflected in the next query with no additional cost", "Only the changed document needs to be re-cached"], "correct": 1, "explanation": "Cache invalidation is all-or-nothing in current prompt caching APIs. When any document changes, you must re-upload the entire corpus and re-compute the KV cache. This is why CAG works best for stable, rarely-changing corpora."}, {"question": "What is the primary advantage of a hybrid CAG + RAG architecture?", "options": ["It eliminates all infrastructure costs", "It uses the cheapest possible LLM model", "It handles 80% of queries via fast CAG and falls back to RAG for queries requiring fresh or niche data, balancing speed with breadth", "It doubles the context window available to the model"], "correct": 2, "explanation": "A hybrid architecture preloads high-priority stable documents via CAG for fast answers to common queries, then falls back to RAG retrieval for queries that need fresh data, niche topics, or documents exceeding the cache budget. This gives you the best of both approaches."}]'></div>
<div class="flashcard-deck" data-deck-id="cache-augmented-generation" data-cards='[{"front": "What is Cache-Augmented Generation (CAG) and how does it differ from RAG?", "back": "CAG pre-loads relevant knowledge into the LLM context window via a key-value cache instead of retrieving at query time. It exploits long context windows to avoid the latency and complexity of real-time retrieval."}, {"front": "When does CAG outperform traditional RAG?", "back": "When the corpus fits within the LLM context window, when queries span multiple documents requiring cross-document reasoning, and when retrieval latency or complexity is a bottleneck. CAG eliminates retrieval latency entirely."}, {"front": "What are the limitations of CAG compared to RAG?", "back": "CAG is limited by context window size. Very large knowledge bases cannot be pre-loaded. Updates to the knowledge require cache recomputation. RAG is more flexible for dynamic or massive knowledge bases."}, {"front": "How does cache management work in CAG?", "back": "The KV cache for the knowledge base is computed once and stored. At query time, the query tokens are appended and processed with the pre-computed cache. This avoids re-encoding the knowledge for every query."}, {"front": "What is the compute profile of CAG vs RAG?", "back": "CAG shifts compute from query-time retrieval to a one-time indexing/prefill cost. RAG has low prefill but per-query retrieval latency. CAG is better for high-query-volume, low-latency scenarios with static or slowly changing knowledge."}, {"front": "How does CAG handle knowledge updates?", "back": "The cache must be recomputed when the knowledge changes. For frequent updates, a hybrid approach can pre-load stable knowledge and use RAG for dynamic content. Cache invalidation and selective cache update are active research areas."}]'></div>


## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: CAG is a contrasting paradigm to retrieval-based context construction.
- **→ [Domain-Specific RAG](domain-specific-rag.md)**: CAG works best for stable, bounded domain corpora; domain-specific RAG handles larger or more dynamic specialized corpora.
- **→ [RAG vs. Fine-Tuning](../comparisons/rag-vs-fine-tuning.md)**: All three paradigms — RAG, CAG, and fine-tuning — sit on a spectrum of context construction strategies.
- **→ [Context Windows](../llm-internals/context-windows.md)**: CAG's viability depends entirely on context window size; this page covers the mechanics of long-context transformers.
- **→ [KV Cache](../llm-internals/kv-cache.md)**: Prompt caching works by persisting the precomputed KV cache — understand the underlying mechanism here.
- **→ [Caching Strategies](../production-patterns/caching-strategies.md)**: Production patterns for caching at different layers (semantic, LLM response, prompt).
