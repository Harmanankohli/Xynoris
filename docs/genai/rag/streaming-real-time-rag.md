---
title: Streaming / Real-Time RAG
tags:
  - genai
  - rag
  - streaming
  - real-time
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Streaming / Real-Time RAG

## TL;DR

Standard RAG assumes a static, batch-indexed corpus. Many applications — news aggregation, customer support, incident response, financial analysis — need near-real-time data. The solution is an incremental indexing pipeline: CDC or webhook events flow into a processing queue, get chunked and embedded, then upsert into the vector DB. Time-weighted retrieval scoring boosts recent documents at query time. The key trade-off is index freshness vs. consistency: eventual consistency is fine for news, but regulated domains need read-after-write guarantees.

## Intuition

Standard RAG is like a library that updates its catalog once a week. If a new book arrives on Tuesday, nobody can find it until Sunday's re-indexing. Real-time RAG is like a live news wire — new stories appear in seconds. You need Change Data Capture (CDC) to monitor the source of truth, a queue to buffer updates, a processing pipeline to chunk and embed, and a vector DB that supports incremental upserts. When a user queries, you also want recent documents to rank higher, even if they're slightly less relevant.

## How It Works

### Incremental Indexing

**Change Data Capture (CDC):** Listen to your database or CMS change log. Every INSERT, UPDATE, or DELETE emits an event. Route that event to a queue, chunk the new/updated content, embed it, and upsert into the vector DB. Typical end-to-end latency: seconds to minutes depending on queue depth and embedding throughput.

**Streaming pipelines:** Kafka or Pulsar topics feed an embedding service. The trade-off is batch vs. micro-batch vs. per-event processing:

| Strategy | Latency | Throughput | Cost |
|----------|---------|------------|------|
| Per-event | ~100ms | Low | High (one embed call per event) |
| Micro-batch (1k events / 5s) | ~5s | High | Medium (batched embed calls) |
| Batch (hourly) | ~1h | Highest | Low (idle between batches) |

**Webhook-driven:** Source system pushes updates via HTTP callback. Your endpoint validates the payload, enqueues it, and returns 200. The queue processor chunks, embeds, and indexes. Simpler than CDC but depends on the source system supporting webhooks.

### Index Freshness vs. Consistency

**Eventual consistency:** The vector DB may serve stale results during an index update. New documents are missing from query results for seconds to minutes. This is acceptable for news, social media feeds, and most analytics.

**Read-after-write consistency:** Required for regulated domains (healthcare, finance) or any system where querying a newly created document immediately must return it. Implemented by the vector DB assigning a monotonically increasing version number per document, and queries filtering for `version <= committed_version`. Few vector DBs support this natively — you may need a proxy layer.

**Index versioning:** For bulk updates (re-embedding all documents with a new model), deploy a blue-green pattern. Build the new index in the background, then swap the query router atomically. The old index serves queries during the build.

### Cache Invalidation

**TTL-based:** Cached RAG responses expire after N minutes. Simple but imprecise — a cached response may reference stale data.

**Event-driven invalidation:** When a source document changes, invalidate all cached responses that cited that document. Requires tracking which documents contributed to which response — a document-to-response mapping table.

**Hybrid:** Short TTL (e.g., 5 min) for time-sensitive queries (news, stock prices) and long TTL (e.g., 24h) for stable content (product documentation, policies).

### Real-Time Retrieval Augmentation

**Hot/cold architecture:** Recent data lives in a fast, small index (hot) stored on SSD or in memory. Historical data lives in a large, slower index (cold) on cheaper storage. Query both in parallel; the hot index returns in milliseconds, the cold index adds latency but provides completeness.

**Time-weighted retrieval:** Boost recency in retrieval scoring. A document's age is the time since it was indexed:

$$\text{score}(d) = \text{relevance}(d, q) \cdot e^{-\lambda \cdot \text{age}(d)}$$


Documents with recent age get a high weight, while older ones are suppressed.

???+ eli5 "🧸 Explain Like I'm 5"
    Time-weighted retrieval keeps search results fresh without ignoring what's relevant. Picture two articles that both match your query, but one was posted 2 minutes ago and the other 2 days ago. Time-weighted retrieval multiplies each article's relevance by a decay factor based on the document's age — recent ones keep nearly full score, old ones get shrunk toward zero. The decay rate sets how fast old news fades: a high decay rate leaves only the freshest, a low decay rate lets older results still compete. It's a freshness filter that still respects relevance.

## Visual Explanation

```mermaid
graph LR
    subgraph Sources
        DB[(Database)]
        CMS[CMS]
        API[External API]
    end

    subgraph Ingestion
        CDC[CDC / Webhooks]
        Q[Processing Queue]
        Chunker[Chunking Service]
        E[Embedding Service]
    end

    subgraph Storage
        VDB[(Vector DB)]
        Hot[(Hot Index)]
        Cold[(Cold Index)]
    end

    subgraph Query
        Router[Query Router]
        Cache[(Response Cache)]
        LLM[LLM]
    end

    DB --> CDC
    CMS --> CDC
    API --> CDC
    CDC --> Q
    Q --> Chunker
    Chunker --> E
    E --> VDB
    VDB --> Hot
    VDB --> Cold
    User[User Query] --> Router
    Router --> Hot
    Router --> Cold
    Router --> Cache
    Router --> LLM
    Cache -.->|invalidate| CDC

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Key Equations

**Time-weighted retrieval score:**

$$\text{score}(d) = \text{relevance}(d, q) \cdot e^{-\lambda \cdot \text{age}(d)}$$

The relevance score (cosine similarity or cross-encoder score) decays exponentially with document age. The decay parameter $\lambda$ controls how aggressively recency is weighted.

| Symbol | Meaning |
|---|---|
| $\text{relevance}(d, q)$ | semantic similarity between document and query |
| $\lambda$ | decay rate (higher = more recency bias) |
| $\text{age}(d)$ | time since document indexed (seconds, minutes, or hours) |

**Mini-example:** Two documents both score 0.8 relevance. Doc A is 1 minute old, Doc B is 60 minutes old. With $\lambda = 0.05$ (per minute), Doc A scores $0.8 \cdot e^{-0.05 \cdot 1} = 0.761$, Doc B scores $0.8 \cdot e^{-0.05 \cdot 60} = 0.8 \cdot 0.0498 = 0.040$. Doc A is ranked first despite equal relevance.

**Cache staleness probability:**

$$P(\text{stale}) = 1 - e^{-\mu \cdot \text{TTL}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The retrieval score multiplies semantic relevance by a freshness weight: e^{-λ·age} starts at
    1 when a document is brand new and decays toward 0 as it gets older. λ is a dial — set it high
    and old documents get crushed even if very relevant; set it low and recency barely matters.
    The staleness probability works the same math in reverse: μ is how often documents in this
    corpus typically change. After TTL seconds, the probability the cached version is outdated is
    1 - e^{-μ·TTL}. For a news site (high μ), even a short TTL gives high P(stale); for a legal
    document corpus (low μ), a long TTL is safe. Together, the two formulas let you tune how
    aggressively to re-fetch vs. serve cached results.

where $\mu$ is the rate of document change. For stable content ($\mu \approx 0$), TTL can be long. For high-churn content (news, social media), short TTL is safer.

## Code Implementation

```python
import json
import time
from datetime import datetime, timezone
from typing import Callable
from openai import OpenAI
import numpy as np

client = OpenAI()

# --- Incremental Indexing Pipeline ---
class StreamingIndexer:
    """Process CDC events and upsert into vector DB."""

    def __init__(self, embed_model: str = "text-embedding-3-small", dims: int = 1024):
        self.embed_model = embed_model
        self.dims = dims
        self.index: dict[str, dict] = {}  # doc_id -> {text, embedding, timestamp}

    def process_event(self, event: dict) -> None:
        """Handle a single CDC event (insert, update, delete)."""
        event_type = event.get("type")
        doc_id = event.get("doc_id")
        content = event.get("content")

        if event_type == "delete":
            self.index.pop(doc_id, None)
            return

        # Chunk (simplified — split by paragraphs)
        chunks = [c.strip() for c in content.split("\n\n") if c.strip()]

        # Embed each chunk
        emb_response = client.embeddings.create(
            model=self.embed_model,
            input=chunks,
            dimensions=self.dims,
        )
        embeddings = [d.embedding for d in emb_response.data]

        # Upsert into index
        self.index[doc_id] = {
            "chunks": chunks,
            "embeddings": embeddings,
            "timestamp": time.time(),
        }

    def process_stream(self, events: list[dict]) -> None:
        """Process a micro-batch of CDC events."""
        for event in events:
            self.process_event(event)

# --- Time-Weighted Retrieval ---
def time_weighted_retrieve(
    query: str,
    indexer: StreamingIndexer,
    top_k: int = 5,
    decay_lambda: float = 0.01,
) -> list[dict]:
    """Retrieve with recency boost."""
    # Embed query
    emb_response = client.embeddings.create(
        model=indexer.embed_model,
        input=[query],
        dimensions=indexer.dims,
    )
    q_emb = np.array(emb_response.data[0].embedding)
    now = time.time()

    scored_docs = []
    for doc_id, doc_data in indexer.index.items():
        doc_embs = np.array(doc_data["embeddings"])
        sims = doc_embs @ q_emb
        max_sim = sims.max() if sims.size > 0 else 0.0

        age_seconds = now - doc_data["timestamp"]
        time_weight = np.exp(-decay_lambda * age_seconds / 60.0)
        final_score = max_sim * time_weight

        scored_docs.append({
            "doc_id": doc_id,
            "score": final_score,
            "text": "\n".join(doc_data["chunks"])[:500],
        })

    scored_docs.sort(key=lambda x: -x["score"])
    return scored_docs[:top_k]

# --- Event-Driven Cache Invalidation ---
class CachedRAG:
    """RAG with document-level cache tracking."""

    def __init__(self):
        self.cache: dict[str, dict] = {}  # query_hash -> {answer, sources: [doc_ids], timestamp}
        self.doc_to_queries: dict[str, set[str]] = {}  # doc_id -> set of query_hashes

    def _hash_query(self, query: str) -> str:
        return str(hash(query))

    def get_or_compute(self, query: str, retrieve_fn: Callable, generate_fn: Callable) -> str:
        qhash = self._hash_query(query)

        # Check cache
        if qhash in self.cache:
            return self.cache[qhash]["answer"]

        # Retrieve and generate
        docs = retrieve_fn(query)
        answer = generate_fn(query, docs)

        # Cache with source tracking
        doc_ids = [d["doc_id"] for d in docs]
        self.cache[qhash] = {
            "answer": answer,
            "sources": doc_ids,
            "timestamp": time.time(),
        }
        for doc_id in doc_ids:
            self.doc_to_queries.setdefault(doc_id, set()).add(qhash)

        return answer

    def invalidate_document(self, doc_id: str) -> None:
        """Remove all cached responses that used this document."""
        query_hashes = self.doc_to_queries.pop(doc_id, set())
        for qhash in query_hashes:
            self.cache.pop(qhash, None)
```

## Interview Angle

- **"How do you handle real-time updates in a RAG system?"** — Implement CDC on the source database, stream events through a processing queue, and upsert into the vector DB. Typical latency is seconds to minutes depending on queue depth and embedding throughput.
- **"What's the trade-off between eventual consistency and read-after-write in real-time RAG?"** — Eventual consistency is simpler and faster, but queries may miss recently indexed documents. Read-after-write requires version tracking or a proxy layer. Choose based on whether stale reads are acceptable for your use case.
- **"How do you prevent cached RAG responses from going stale?"** — TTL-based invalidation is simplest. Event-driven invalidation (invalidate when source doc changes) is more precise but requires tracking which documents each response used. Hybrid approaches work well: short TTL for time-sensitive queries, long TTL for stable content.
- **"How do you weight recent documents higher in retrieval?"** — Time-weighted retrieval: multiply the relevance score by an exponential decay $e^{-\lambda \cdot \text{age}(d)}$. The decay rate $\lambda$ controls how aggressively recency is weighted. Tune it on a held-out set.
- **"What is the hot/cold architecture for real-time RAG?"** — Recent data goes in a fast, small index (hot, on SSD/memory). Historical data goes in a large, slower index (cold, on cheaper storage). Query both in parallel. The hot index handles the majority of time-sensitive queries.
- **"How do you handle a burst of incoming documents (e.g., breaking news)?"** — Buffer events in a queue, batch them by micro-batch (e.g., 500 docs or 5 seconds), then embed and upsert in bulk. Scale the embedding service horizontally. Consider dropping non-essential documents during overload.
- **"What changes in the vector DB choice for real-time workloads?"** — You need a vector DB that supports incremental upserts without full re-indexing. Pinecone, Qdrant, and Weaviate support this. Some require re-indexing the entire collection when adding documents — avoid those.

## Common Follow-Up Questions

1. How do you handle DELETE events in the vector DB?
2. What happens if the embedding service goes down during a burst?
3. How do you tune the decay parameter $\lambda$ in time-weighted retrieval?
4. How do you implement read-after-write consistency in a vector DB that doesn't support it natively?
5. What's the recovery strategy when the processing queue backs up by hours?

## Common Mistakes

- **Not handling deletes.** Removing a document from the source doesn't automatically remove it from the vector index. You must process DELETE events explicitly.
- **Ignoring ordering guarantees.** Events for the same document arriving out of order (update before insert, older update after newer update) can corrupt the index. Use a monotonically increasing sequence number or timestamp per document.
- **Using per-event embedding for high-throughput pipelines.** Calling the embedding API once per event is slow and expensive. Micro-batch (500 docs or 5 seconds) reduces cost and improves throughput.
- **Not instrumenting index freshness.** Without monitoring the lag between source update and vector DB update, you won't know when queries are seeing stale data.
- **Setting TTL too aggressively for event-driven invalidation.** Without response-source tracking, you can't invalidate precisely. Build the doc-to-response mapping early.

## System Design Angle

**Latency budget for real-time RAG:**
- CDC capture: ~10-100ms
- Queue transit: ~50-200ms
- Chunking + embedding: ~200-500ms (micro-batch)
- Vector DB upsert: ~50-200ms
- Total (event → indexed): ~0.3-1s

**Cost model:**
- Embedding: 1M docs/day × ~$0.0001/doc = $100/day (OpenAI embedding API).
- Vector DB: $500-2000/month depending on dimension count and index size.
- Queue + processing: minimal (Kafka/Pulsar for high throughput, SQS for lower).

**Scaling:**
- Embedding service: horizontally scalable (stateless).
- Vector DB: shard by time range (hot: last 24h on one shard, cold: remaining on others).
- Queue: partition by document source or region.

**When to skip real-time RAG:**
- Corpus changes less than once per day — batch indexing is simpler and cheaper.
- Use case tolerates stale data (e.g., legal document search, historical archives).
- No CDC or webhook support from the source system.

## Connections

- **→ [Vector Databases](vector-databases.md)**: Needs that support incremental upserts and sharding by time.
- **→ [Production Patterns: Caching Strategies](../production-patterns/caching-strategies.md)**: TTL-based and event-driven invalidation patterns apply directly.
- **→ [Production Patterns: Streaming Architecture](../production-patterns/streaming-architecture.md)**: Kafka/Pulsar patterns for the ingestion pipeline.
- **→ [RAG Fundamentals](rag-fundamentals.md)**: The base pipeline that this page extends with real-time capabilities.
- **→ [Advanced RAG](advanced-rag.md)**: Real-time RAG is compatible with query decomposition and multi-hop — each hop can time-weight results.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary difference between standard RAG and real-time RAG?", "options": ["Real-time RAG uses a different LLM than standard RAG", "Standard RAG assumes a static, batch-indexed corpus while real-time RAG incrementally indexes changes as they occur", "Real-time RAG does not retrieve documents — it only generates from the model", "Standard RAG is slower at generation time than real-time RAG"], "correct": 1, "explanation": "Standard RAG indexes the corpus in batches (hourly, daily), so new documents are invisible until the next re-index. Real-time RAG uses CDC, webhooks, or streaming to process changes incrementally, making documents searchable within seconds to minutes of their creation."}, {"question": "What is the purpose of the decay parameter in time-weighted retrieval?", "options": ["It controls how many documents are retrieved", "It controls how aggressively recency is weighted — higher values decay older document scores faster", "It controls the size of the embedding model", "It sets the TTL for cached responses"], "correct": 1, "explanation": "The decay parameter in the time-weighted retrieval score determines how quickly a document relevance decays with age. A higher gives more weight to recent documents, suppressing older ones more aggressively. Tune it based on how time-sensitive your use case is."}, {"question": "Which cache invalidation strategy is most precise for real-time RAG?", "options": ["TTL-based invalidation with a fixed timeout", "Event-driven invalidation that tracks which documents each response used", "Cache-all with no invalidation", "Random eviction"], "correct": 1, "explanation": "Event-driven invalidation tracks which source documents contributed to each cached response. When a document changes, the system can precisely invalidate only the affected responses. This is more efficient than TTL-based approaches, which may evict fresh responses or keep stale ones until the timeout."}, {"question": "What is the hot/cold architecture for real-time RAG?", "options": ["Using two LLMs — one hot, one cold — to generate answers", "Recent data in a fast, small index and historical data in a larger, slower index", "Keeping the vector DB on a hot server vs. a cold server for redundancy", "Only indexing documents that have been queried recently"], "correct": 1, "explanation": "The hot index stores recent data on fast storage (SSD or memory) for millisecond retrieval, while the cold index stores historical data on cheaper, slower storage. Query both in parallel the hot index covers the most time-sensitive queries and the cold index provides completeness."}, {"question": "What is the recommended batch strategy for high-throughput streaming ingestion?", "options": ["Process every event individually for lowest latency", "Use micro-batching (e.g., 500 docs or 5 seconds) to balance latency and embedding throughput", "Batch hourly to minimize cost", "Skip embedding and use keyword search for all new documents"], "correct": 1, "explanation": "Per-event embedding is slow and expensive. Micro-batching groups events into small batches before calling the embedding service, which amortizes the overhead of each API call and typically achieves sub-second latency while dramatically reducing cost. Hourly batching is too slow for real-time needs."}]'></div>
<div class="flashcard-deck" data-deck-id="streaming-real-time-rag" data-cards='[{"front": "What is streaming RAG and what challenges does it address?", "back": "Streaming RAG handles continuously arriving data (news feeds, social media, IoT sensors). It must index data in real-time, update retrieval indices without downtime, and ensure freshness without degrading query performance."}, {"front": "How does streaming indexing work in RAG?", "back": "New documents are embedded and inserted into the vector index incrementally. For HNSW, new vectors can be inserted into the graph without rebuilding. For IVF, new clusters update incrementally. Background rebalancing handles index quality."}, {"front": "What is time-decay retrieval?", "back": "Retrieval scoring incorporates temporal decay: newer documents get a boost, older ones get discounted. The decay function can be linear, exponential, or step-function based on application requirements. Essential for news and real-time data."}, {"front": "How does streaming RAG handle concept drift?", "back": "As the data distribution changes (new topics, slang, events), the embedding model may become outdated. Solutions include periodic fine-tuning of the embedding model, online learning for the retriever, or adaptive query expansion based on recent queries."}, {"front": "What are the throughput considerations for streaming RAG?", "back": "Indexing throughput must match data arrival rate. Query latency must remain low despite concurrent indexing. Techniques include separate indexing and querying instances, write-ahead logging, and eventual consistency between index and data source."}, {"front": "What is real-time personalization in streaming RAG?", "back": "The system tailors retrieval to individual users based on their real-time behavior (clicks, dwell time, queries). User profiles are updated continuously and used to re-rank or filter retrieved results for each user session."}]'></div>


