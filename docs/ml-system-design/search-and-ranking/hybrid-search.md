---
title: "Hybrid Search"
tags:
  - ml-system-design
  - search-ranking
  - hybrid-search
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Hybrid Search

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Semantic Search](semantic-search.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Keyword search (BM25) finds exact word matches — great if you type "Python documentation" but terrible for "how do I loop over a list." Semantic search finds conceptually similar documents — great for natural language but sometimes misses exact technical terms. Hybrid search combines both: keyword matching for precision, semantic vectors for recall. The engineering challenge is fusing two ranked lists from different systems into one coherent ranking that benefits from both without being worse than either.

## Problem Statement

Design a hybrid search system that combines lexical (BM25) and semantic (dense) retrieval to get the best of both worlds: exact keyword matching for precise queries and semantic understanding for natural language queries. The system must handle 50K QPS, retrieve from a 1B document corpus, and fuse results from both retrieval methods within a 50ms retrieval budget.

## Clarifying Questions to Ask

- **Why not just dense retrieval?** Because dense retrieval fails on exact-match queries ("iPhone 15 Pro Max 256GB SKU:A2848"), rare entities ("B08N5WRWNW" — an ASIN), and structured filters ("price < $100"). BM25 handles these perfectly.
- **Why not just BM25?** Because BM25 fails on synonym-heavy and paraphrased queries. "affordable wireless headphones" won't match "cheap Bluetooth earbuds." Dense retrieval captures semantic similarity.
- **Fusion strategy**: How do we combine results? Reciprocal Rank Fusion (RRF) is simple and effective. Learned fusion requires training data.
- **Latency**: Can we afford to run both in parallel? If retrieval budget is 50ms, both BM25 (~10ms) and dense (~15ms) fit within parallel execution.

## Why Hybrid?

| Query Type | BM25 | Dense | Hybrid |
|-----------|------|-------|--------|
| Exact match: "iPhone 15 Pro Max 256GB" | Excellent | Poor | Excellent |
| Semantic: "affordable wireless headphones" | Poor | Excellent | Excellent |
| Mixed: "nike running shoes under 100" | Good | Good | Excellent |
| Rare entity: "B08N5WRWNW" | Excellent | Poor | Excellent |
| Long-tail: "gift for mom who loves gardening" | Poor | Excellent | Excellent |

The key insight: **BM25 and dense retrieval have complementary failure modes.** Hybrid search covers both.

## High-Level Architecture

```mermaid
graph LR
    A[User Query] --> B[Query Understanding]
    B --> C[Query Embedding<br/>Bi-encoder]
    B --> D[Tokenized Query<br/>BM25 terms]

    C --> E[Dense Retrieval<br/>ANN search]
    D --> F[Lexical Retrieval<br/>Inverted index]

    E --> G[Top-K Dense Results<br/>~500 candidates]
    F --> H[Top-K BM25 Results<br/>~500 candidates]

    G --> I[Fusion / Merge<br/>RRF or weighted]
    H --> I

    I --> J[Unified Top-1000]
    J --> K[Re-Ranker<br/>LambdaMART / Cross-encoder]
    K --> L[Final Ranking]

    M[Document Index] --> E
    M --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Lexical Retrieval (BM25)

### BM25 Scoring

```text
BM25(D, Q) = Σ IDF(qi) × [f(qi, D) × (k1 + 1)] / [f(qi, D) + k1 × (1 - b + b × |D|/avgdl)]
```

| Parameter | Typical Value | Effect |
|-----------|--------------|--------|
| k1 | 1.2-2.0 | Term frequency saturation |
| b | 0.75 | Document length normalization |
| avgdl | Corpus average | Normalization baseline |

### BM25 Strengths and Weaknesss

| Strengths | Weaknesses |
|-----------|-----------|
| Exact keyword matching | No semantic understanding |
| Fast (inverted index, ~10ms) | Fails on synonyms and paraphrases |
| No training data needed | Doesn't understand query intent |
| Works with structured filters | Vocabulary mismatch problem |
| Battle-tested (Elasticsearch, Solr) | Bag-of-words — ignores word order |

## Step 2: Dense Retrieval

### Bi-Encoder Pipeline

| Component | Implementation | Latency |
|-----------|---------------|---------|
| Query encoder | Sentence transformer (E5-Large, 335M params) | ~5ms |
| Document embeddings | Precomputed, stored in vector index | N/A |
| ANN search | FAISS/ScaNN, 256 shards | ~10ms |
| Total | — | ~15ms |

### Dense Retrieval Strengths and Weaknesses

| Strengths | Weaknesses |
|-----------|-----------|
| Semantic understanding | Misses exact keyword matches |
| Handles synonyms and paraphrases | Requires training data |
| Captures query intent | Slower than BM25 (embedding + ANN) |
| Works across languages (multilingual models) | Opaque — hard to debug failures |
| Handles long-tail queries | Embedding drift over time |

## Step 3: Fusion Strategies

### Reciprocal Rank Fusion (RRF)

The simplest and most widely used fusion method. No training data required.

```text
RRF_score(d) = Σ 1 / (k + rank_i(d))
```

Where `k = 60` (standard constant) and `rank_i(d)` is the rank of document d in retrieval source i.

**Example**:

| Document | BM25 Rank | Dense Rank | RRF Score |
|----------|-----------|-----------|-----------|
| Doc A | 1 | 5 | 1/(60+1) + 1/(60+5) = 0.0318 |
| Doc B | 3 | 2 | 1/(60+3) + 1/(60+2) = 0.0320 |
| Doc C | 10 | 1 | 1/(60+10) + 1/(60+1) = 0.0307 |

Doc B wins — it ranks well in both lists, even though it's #1 in neither.

**Why RRF works**: It's robust to score scale differences between BM25 and dense retrieval. BM25 scores range 0-25, dense similarities range 0-1. RRF only uses ranks, not raw scores.

### Weighted Combination

```text
hybrid_score(d) = α × BM25_score(d) + (1-α) × dense_score(d)
```

| α Value | Behavior |
|---------|----------|
| 1.0 | Pure BM25 |
| 0.5 | Equal weight |
| 0.3 | Dense-heavy (good for semantic queries) |
| Dynamic | α varies by query intent (higher for navigational, lower for informational) |

**Challenge**: Score normalization. BM25 and dense scores are on different scales. Use min-max normalization per query or Z-score normalization.

### Learned Fusion

Train a model to combine retrieval scores:

| Approach | Input | Model | Training Data |
|----------|-------|-------|--------------|
| Score interpolation | BM25 score, dense score, rank positions | Linear model | Click logs |
| Feature-based fusion | BM25 score, dense score, query features, doc features | LambdaMART | Relevance labels |
| Cross-encoder reranking | Full (query, document) text | BERT cross-encoder | Human judgments |

**Interview tip**: Start with RRF (no training data needed, works well). Then discuss how you'd improve with learned fusion once you have click data.

## Step 4: Sparse-Dense Hybrid Models

### Beyond BM25 + Bi-Encoder

Newer models blur the line between sparse and dense retrieval:

| Model | Type | Approach | Strengths |
|-------|------|----------|-----------|
| **SPLADE** | Sparse learned | Learns term weights via transformer, produces sparse vectors | Interpretable, efficient inverted index |
| **ColBERT** | Late interaction | Token-level embeddings + MaxSim scoring | Fine-grained matching, better than bi-encoder |
| **ColBERTv2** | Late interaction + compression | Compressed token embeddings | Lower storage, same quality |
| **DRAGON** | Dense + sparse | Dual encoder with sparse attention | Handles both exact and semantic |

### SPLADE: Sparse Lexical and Expansion

SPLADE learns which terms to weight and which to expand, producing a sparse vector over the vocabulary:

```text
Query: "wireless headphones"
SPLADE sparse vector:
  wireless: 2.3
  headphones: 3.1
  bluetooth: 1.8    (learned expansion)
  earbuds: 1.2      (learned expansion)
  audio: 0.8        (learned expansion)
```

**Advantage**: Uses the same inverted index infrastructure as BM25, but with learned term weights and automatic expansion. No ANN index needed.

### ColBERT: Late Interaction

ColBERT encodes each token independently and uses MaxSim (maximum similarity) at retrieval time:

```text
Query tokens: [wireless, headphones, noise, cancelling]
Document tokens: [sony, wh-1000xm5, wireless, noise, cancelling, headphone, review]

MaxSim score = Σ max_j sim(q_i, d_j)
  wireless → max sim with "wireless" = 0.95
  headphones → max sim with "headphone" = 0.90
  noise → max sim with "noise" = 0.98
  cancelling → max sim with "cancelling" = 0.99
  Total: 3.82
```

**Advantage over bi-encoder**: Captures token-level interactions without the O(n) cost of cross-encoders. Precomputed document token embeddings enable efficient retrieval.

## Step 5: Index Management

### Dual Index Architecture

```mermaid
graph TD
    A[Document Ingestion] --> B[Text Processing]
    B --> C[BM25 Index<br/>Elasticsearch]
    B --> D[Embedding Model]
    D --> E[Vector Index<br/>FAISS/ScaNN]

    F[Index Sync Service] --> C
    F --> E
    F --> G[Consistency Check]

    H[Document Update] --> F
    I[Document Delete] --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Concern | BM25 Index | Vector Index |
|---------|-----------|-------------|
| Update latency | Near real-time (Elasticsearch refresh, ~1s) | Batch (re-encode + rebuild, hours) |
| Storage | Inverted index (~500GB for 1B docs) | Vectors (~2TB for 1B × 1024d) |
| Delete | Immediate (mark deleted) | Rebuild shard or tombstone |
| Consistency | Source of truth | May lag BM25 by hours |

### Index Refresh Strategy

| Strategy | BM25 | Dense | Tradeoff |
|----------|------|-------|----------|
| Real-time | Elasticsearch near-real-time | Not feasible | Best freshness, high cost |
| Hourly | Elasticsearch | Re-encode changed docs, update index | Good freshness, moderate cost |
| Daily | Standard | Full re-encode + rebuild | Stale, low cost |
| Hybrid | Real-time | Hourly for hot docs, daily for full rebuild | Best tradeoff |

**Interview tip**: Index consistency between BM25 and dense indices is a real operational challenge. A document may be findable via BM25 but not yet in the vector index. Discuss how to handle this (staleness penalty, dual-source union).

## Step 6: When Each Approach Wins

### Query Characteristics and Best Retrieval

| Query Characteristic | Best Approach | Example |
|---------------------|---------------|---------|
| Exact product name | BM25 | "Sony WH-1000XM5" |
| SKU or ID | BM25 | "B08N5WRWNW" |
| Brand + attribute | BM25 | "Nike Air Max 90 black" |
| Natural language | Dense | "comfortable shoes for standing all day" |
| Synonym-heavy | Dense | "cheap Bluetooth earbuds" → "affordable wireless headphones" |
| Cross-lingual | Dense | "tênis de corrida" (Portuguese) → running shoes |
| Ambiguous | Hybrid | "apple" (tech vs. fruit) |
| Multi-intent | Hybrid | "gifts for dad who likes cooking and fishing" |

### Adaptive Weighting

Adjust α (BM25 vs. dense weight) based on query characteristics:

```text
if query is navigational (brand/entity detected):
    α = 0.8 (favor BM25 for exact match)
elif query is long-tail (>5 words, no entities):
    α = 0.2 (favor dense for semantic understanding)
elif query has structured filters (price, size):
    α = 0.7 (BM25 with filters, dense may ignore structure)
else:
    α = 0.5 (balanced hybrid)
```

## Common Mistakes

1. **Running only dense retrieval**: You will fail on exact-match queries, SKUs, and rare entities. Always maintain a BM25 path.
2. **Naive score combination**: BM25 scores (0-25) and dense similarities (0-1) are not comparable. Use RRF (rank-based) or normalize scores before combining.
3. **Ignoring index consistency**: If the vector index is rebuilt daily but BM25 is real-time, newly added documents are only findable via BM25. Document this and handle gracefully.
4. **Over-engineering fusion**: Start with RRF. It works well and requires no training data. Only move to learned fusion if you have enough relevance labels to train reliably.
5. **Forgetting to deduplicate**: BM25 and dense retrieval may return the same document. Deduplicate before fusion to avoid inflated scores.

## Interview Angle

**Time allocation (30 min)**:

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Why hybrid | Complementary failure modes, coverage of all query types |
| 3-8 min | BM25 retrieval | Inverted index, field boosting, exact match strength |
| 8-13 min | Dense retrieval | Bi-encoder, ANN, semantic understanding |
| 13-18 min | Fusion strategies | RRF, weighted combination, learned fusion |
| 18-22 min | Advanced models | SPLADE, ColBERT, sparse-dense spectrum |
| 22-26 min | Index management | Dual index, consistency, refresh strategy |
| 26-30 min | Adaptive weighting | Query-dependent α, when each approach wins |

**What interviewers look for**:
- Can articulate why neither BM25 nor dense alone is sufficient
- Knows RRF as the default fusion strategy
- Understands the index consistency challenge
- Can discuss SPLADE/ColBERT as modern alternatives
- Thinks about query-dependent weighting

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is Reciprocal Rank Fusion (RRF) the recommended starting point for combining BM25 and dense retrieval results?", "options": ["RRF always produces the best results", "RRF uses ranks rather than raw scores, making it robust to the different score scales between BM25 (0-25) and dense retrieval (0-1), and requires no training data", "RRF is the fastest fusion method", "RRF requires the least memory"], "correct": 1, "explanation": "BM25 scores and dense similarity scores are on fundamentally different scales and cannot be directly compared. RRF avoids this problem entirely by using only rank positions, combining them as 1/(k+rank) with k=60. This makes it simple, effective, and requires no normalization or training data."}, {"question": "What is SPLADE and how does it differ from traditional BM25?", "options": ["SPLADE is a dense retrieval model that replaces BM25 entirely", "SPLADE learns term weights via a transformer and produces sparse vectors over the vocabulary with automatic term expansion, using the same inverted index infrastructure as BM25", "SPLADE is a cross-encoder reranker", "SPLADE is a method for merging BM25 and dense results"], "correct": 1, "explanation": "SPLADE produces sparse vectors where each dimension corresponds to a vocabulary term with a learned weight. It automatically expands queries (e.g., wireless might activate bluetooth, earbuds) while maintaining compatibility with inverted index infrastructure. This bridges the gap between sparse and dense retrieval."}, {"question": "Why does pure dense retrieval fail on certain query types?", "options": ["Dense retrieval is always slower than BM25", "Dense retrieval misses exact-match queries like SKUs, rare entities, and structured filters because semantic similarity does not capture precise keyword matching", "Dense retrieval requires too much training data", "Dense retrieval cannot handle multi-word queries"], "correct": 1, "explanation": "Dense retrieval maps queries and documents to continuous vectors where semantic similarity dominates. Exact matches like product SKU numbers (B08N5WRWNW), specific model names, or structured filters (price < $100) rely on precise keyword matching that semantic embeddings cannot reliably capture."}, {"question": "What is the main operational challenge with maintaining a hybrid search system?", "options": ["BM25 and dense models cannot share the same document corpus", "Index consistency between BM25 (near real-time updates) and dense vector index (rebuilt in batches) means newly added documents may only be findable via one retrieval method", "Dense retrieval always lags behind BM25 by days", "BM25 indexes cannot be updated incrementally"], "correct": 1, "explanation": "BM25 indexes like Elasticsearch support near real-time updates (~1 second), but vector indexes require re-encoding documents and rebuilding shards (hours). This means a newly added document might be findable via BM25 but not yet in the vector index. Systems must handle this staleness gracefully."}, {"question": "When should the alpha weighting between BM25 and dense retrieval be dynamically adjusted?", "options": ["Alpha should always be 0.5 for equal weighting", "Alpha should be higher (favoring BM25) for navigational queries with brand/entity matches and lower (favoring dense) for long-tail descriptive queries", "Alpha should be adjusted randomly for exploration", "Alpha should only be tuned during model training, not at serving time"], "correct": 1, "explanation": "Query characteristics determine which retrieval method is stronger. Navigational queries with brand names benefit from BM25 exact matching (high alpha), while long-tail descriptive queries like gift for mom who loves gardening benefit from dense semantic understanding (low alpha). A lightweight classifier can route queries."}]'></div>
