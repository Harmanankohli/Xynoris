---
title: "Design Semantic Search for E-Commerce"
tags:
  - ml-system-design
  - search-ranking
  - semantic-search
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Design Semantic Search for E-Commerce

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Hybrid Search](hybrid-search.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Semantic search understands what you mean, not just what you typed. "Affordable wireless headphones" should surface "cheap Bluetooth earbuds" even though they share no words — because the meaning is the same. The system encodes both queries and products into embedding vectors where semantically similar things land near each other, then finds the nearest products at query time. At e-commerce scale with 500M products, the engineering challenge is making that nearest-neighbor search fast enough for real-time use.

## Problem Statement

Design a semantic search system for an e-commerce platform with 500M+ product listings. The system must understand user intent beyond keyword matching — "affordable wireless headphones" should match "cheap Bluetooth earbuds." Handle 20K QPS with end-to-end latency under 200ms, returning semantically relevant results ranked by relevance and purchase likelihood.

## Clarifying Questions to Ask

- **Corpus size and growth**: How many products? How many new listings per day? This determines index architecture and refresh strategy.
- **Hybrid vs. pure semantic**: Should we replace BM25 entirely or run hybrid (keyword + semantic)? Pure semantic often fails on exact-match queries like brand names or SKUs.
- **Latency budget**: Is 200ms end-to-end including network? How much of that can retrieval consume vs. ranking?
- **Multilingual**: Do we need cross-lingual search (query in English, products in German)?
- **Query types**: What fraction are short (1-3 words) vs. long-tail descriptive queries? Short queries benefit more from semantic understanding.

## High-Level Architecture

```mermaid
graph LR
    A[User Query] --> B[Query Encoder<br/>Sentence Transformer]
    B --> C[Query Embedding<br/>768-d vector]
    C --> D[ANN Search<br/>FAISS / ScaNN]
    D --> E[Top-K Candidates<br/>~500 products]

    F[Product Catalog] --> G[Document Encoder<br/>Same transformer]
    G --> H[Product Embeddings<br/>Precomputed]
    H --> I[Vector Index<br/>HNSW / IVF-PQ]
    I --> D

    E --> J[Re-Ranker<br/>Cross-encoder or LTR]
    J --> K[Ranked Results]

    L[Feature Store] --> J
    M[Query Understanding] --> A

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Dense Retrieval Fundamentals

### Bi-Encoders

The core of semantic search is the **bi-encoder** architecture. A single transformer model independently encodes the query and document into fixed-dimensional embeddings. Relevance is computed as cosine similarity or dot product between the two vectors.

| Component | Query Side | Document Side |
|-----------|-----------|---------------|
| Encoder | Same transformer | Same transformer |
| Input | Query text | Title + description + attributes |
| Output | 768-d vector | 768-d vector |
| Computed | At query time | Offline, precomputed |
| Latency | ~5ms | N/A (pre-indexed) |

**Why bi-encoder over cross-encoder for retrieval**: Cross-encoders jointly encode (query, document) pairs — more accurate but O(n) per query. Bi-encoders enable ANN search, reducing retrieval to O(log n). Use cross-encoders only for reranking the top-K candidates.

### Model Choices

| Model | Parameters | Dimensions | Speed | Quality (MTEB) |
|-------|-----------|-----------|-------|----------------|
| all-MiniLM-L6-v2 | 22M | 384 | Fast | Good |
| E5-Large-v2 | 335M | 1024 | Medium | Strong |
| BGE-Large-1.5 | 335M | 1024 | Medium | Strong |
| GTE-Large | 335M | 1024 | Medium | Strong |
| OpenAI text-embedding-3-large | Undisclosed | 3072 | API | Very strong |

**Interview tip**: Start with E5 or BGE as your default choice. Mention that model selection depends on the latency budget — smaller models (MiniLM) trade ~5% quality for 3x speed.

## Step 2: Training Dense Retrieval Models

### Contrastive Learning Framework

Train the bi-encoder with contrastive loss: pull relevant (query, document) pairs close in embedding space, push irrelevant pairs apart.

**Loss function**: InfoNCE (Noise Contrastive Estimation)

```text
L = -log(exp(sim(q, d+) / τ) / Σ exp(sim(q, di) / τ))
```

Where `d+` is the positive document and `di` ranges over all negatives in the batch.

### Negative Mining Strategies

| Strategy | Description | Quality | Cost |
|----------|-------------|---------|------|
| Random negatives | Sample random documents from corpus | Low — too easy | Cheap |
| In-batch negatives | Other positives in the batch serve as negatives | Medium | Free |
| Hard negatives | Mine top-K from BM25 or a weaker model that the positive beats | High | Moderate |
| Denoised hard negatives | Apply margin-based loss to reduce false negatives | Highest | Moderate |

**In-batch negatives**: For a batch of B pairs, each query has 1 positive and B-1 negatives. This gives B² comparisons per batch for free. Requires large batch sizes (256-1024) for effectiveness.

**Hard negatives**: Run BM25 or a pretrained bi-encoder, retrieve top-100 for each query, and sample negatives from ranks 10-50 (not top-10 — those may be unlabeled positives). This teaches the model fine-grained distinctions.

### Training Data

| Source | Volume | Quality | Use |
|--------|--------|---------|-----|
| Click logs (query → purchased product) | 10B+ pairs | Noisy but massive | Primary training data |
| Human relevance judgments | 1M pairs | High | Evaluation + fine-tuning |
| Synthetic (LLM-generated paraphrases) | 10M pairs | Medium | Augmentation for tail queries |
| Category browse paths | 500M pairs | Medium | Implicit query-document pairs |

**Interview tip**: Emphasize the data flywheel — click data is abundant but noisy, human labels are scarce but high quality. Train on clicks, calibrate on labels, evaluate on held-out labels.

## Step 3: Indexing and ANN Search

### ANN Algorithms

| Algorithm | Type | Build Time | Query Speed | Memory | Recall@10 |
|-----------|------|-----------|-------------|--------|-----------|
| HNSW | Graph-based | Slow | ~0.1ms | High (full vectors + graph) | 98%+ |
| IVF-Flat | Cluster + brute-force | Fast | ~1ms | High | 99%+ |
| IVF-PQ | Cluster + quantization | Medium | ~0.5ms | Low (compressed) | 92-95% |
| ScaNN | Learned quantization | Medium | ~0.3ms | Low | 95-97% |
| DiskANN | Graph on disk | Slow | ~5ms | Very low | 96%+ |

### Vector Databases vs. Libraries

| Option | Type | Best For |
|--------|------|----------|
| FAISS (Meta) | Library | Custom pipelines, full control |
| ScaNN (Google) | Library | Best speed-recall tradeoff |
| Milvus | Distributed DB | Managed scaling, filtering |
| Pinecone | Managed DB | Quick setup, serverless |
| Weaviate | DB + hybrid | Hybrid search built-in |
| Qdrant | DB + filtering | Payload filtering during ANN |

**Interview recommendation**: FAISS or ScaNN for the technical deep-dive; mention a managed DB for operational simplicity.

### Index Architecture at Scale

```text
500M products × 1024 dimensions × 4 bytes = ~2TB raw vectors

Options:
  1. IVF-PQ: 2TB → ~200GB (10x compression), recall@10 = 93%
  2. HNSW: 2TB + graph overhead (~500GB), recall@10 = 98%
  3. ScaNN: 2TB → ~300GB, recall@10 = 96%

Chosen: ScaNN with 256 shards
  - 256 machines, each holding ~2M vectors
  - Query fan-out to all shards, merge top-K from each
  - Total latency: ~15ms (5ms encode + 10ms ANN)
```

## Step 4: Query-Document Asymmetry

A critical challenge: queries and documents have very different structures and lengths.

| Aspect | Query | Document |
|--------|-------|----------|
| Length | 2-5 words | Title (10 words) + description (100 words) + attributes |
| Structure | Free text | Structured fields (brand, category, price) |
| Intent | Implicit, ambiguous | Explicit, detailed |
| Volume | 20K QPS | 500M static |

### Solutions

1. **Separate encoders**: Use different transformer weights for queries and documents. Allows each to specialize. Requires both encoders to output the same embedding space.
2. **Prefix tokens**: Prepend `"query: "` or `"passage: "` to the input text (E5 approach). Single encoder, but the prefix signals the role.
3. **Asymmetric truncation**: Truncate queries to 32 tokens, documents to 256 tokens. Use mean pooling for documents, CLS token for queries.
4. **Late interaction**: ColBERT encodes each token independently and uses MaxSim at retrieval time. Captures fine-grained token-level matching.

**Interview tip**: This is a favorite follow-up question. Demonstrate awareness that naively encoding a 500-word product description with the same model as a 3-word query produces poor results. The asymmetric design is the fix.

## Step 5: Scaling Semantic Search

### Sharding Strategy

| Strategy | How It Works | Tradeoff |
|----------|-------------|----------|
| Product-based sharding | Shard by product ID hash | Even load, no locality |
| Category-based sharding | Shard by product category | Can route queries by intent, uneven sizes |
| Hybrid | Category shards with ID-based sub-shards | Best of both, more complex |

### Caching Layers

| Layer | What to Cache | Hit Rate | TTL |
|-------|--------------|----------|-----|
| Query embedding cache | Precomputed query vectors for frequent queries | 60-80% for head queries | 24h |
| Result cache | Full top-K results for exact query matches | 30-50% | 1h |
| Document embedding cache | Hot product vectors in memory | N/A (precomputed) | On index refresh |

### Distributed Search Flow

```text
Query arrives at load balancer
  → Route to query service (stateless, autoscale)
  → Encode query embedding (~5ms)
  → Check embedding cache → cache hit? return cached vector
  → Fan-out ANN search to 256 shards in parallel (~10ms)
  → Each shard returns top-100 candidates
  → Merge-sort to global top-500 (~2ms)
  → Feature assembly + re-ranking (~20ms)
  → Return results

Total: ~40ms p50, ~80ms p99
```

## Step 6: Evaluation

### Offline Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| Recall@10 | Fraction of relevant docs in top-10 | >90% |
| Recall@100 | Fraction of relevant docs in top-100 | >98% |
| MRR | Mean reciprocal rank of first relevant result | >0.6 |
| NDCG@10 | Normalized discounted cumulative gain | >0.65 |
| Human relevance | Side-by-side comparison with BM25 baseline | >60% preferred |

### Online Metrics

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| Click-through rate | User engagement with results | Baseline + 10% |
| Add-to-cart rate | Purchase intent signal | Baseline + 5% |
| Zero-result rate | Failed searches | <2% |
| Reformulation rate | User had to re-search | <15% |
| Session success | User found and purchased | Baseline + 8% |

### Evaluation Pipeline

1. **Golden set**: 10K query-product pairs with human relevance labels (0-4 scale).
2. **Regression detection**: Run daily. Alert if NDCG@10 drops >0.5% vs. previous day.
3. **A/B testing**: 7-day minimum. Compare semantic search vs. BM25 baseline. Segment by query length.

## Common Mistakes

1. **Ignoring exact-match queries**: "iPhone 15 Pro Max 256GB" is best served by keyword search. Pure semantic search may return similar but wrong products. Always run hybrid.
2. **Stale embeddings**: Product titles and descriptions change. Re-encode embeddings on document update, not just on a fixed schedule.
3. **Small training batch sizes**: Contrastive learning needs large batches (256+) for enough in-batch negatives. Small batches produce weak training signals.
4. **Over-compressing vectors**: PQ compression to 64 bytes per vector may save memory but drops recall@10 below 90%. Profile the recall-latency tradeoff for your use case.
5. **No query-side caching**: 60-80% of queries are head queries. Caching query embeddings alone saves 5ms per query at massive scale.

## Interview Angle

**Time allocation (30 min)**:

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem framing | 500M products, 20K QPS, semantic understanding beyond keywords |
| 3-8 min | Bi-encoder architecture | Encode query and document separately, cosine similarity, ANN search |
| 8-13 min | Training | Contrastive learning, in-batch negatives, hard negative mining |
| 13-18 min | Indexing | HNSW vs. IVF-PQ vs. ScaNN, sharding, FAISS architecture |
| 18-22 min | Query-document asymmetry | Separate encoders, prefix tokens, ColBERT late interaction |
| 22-26 min | Scaling | Sharding, caching, distributed search flow |
| 26-30 min | Evaluation & edge cases | Recall@k, hybrid fallback, exact-match handling |

**What interviewers look for**:
- Understanding of why bi-encoders enable efficient retrieval (vs. cross-encoders)
- Awareness of the hard negative mining importance
- Practical knowledge of ANN algorithm tradeoffs
- Ability to reason about query-document asymmetry
- Scalability thinking (sharding, caching, fallback strategies)

See also: [RAG Systems](../../genai/rag/rag-fundamentals.md), [Serving Frameworks](../../genai/inference-optimization/serving-frameworks.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is a bi-encoder used for retrieval instead of a cross-encoder?", "options": ["Bi-encoders are always more accurate", "Bi-encoders independently encode query and document, enabling pre-computed document embeddings and ANN search in O(log n), while cross-encoders require O(n) forward passes per query", "Cross-encoders cannot handle long documents", "Bi-encoders require less training data"], "correct": 1, "explanation": "Cross-encoders jointly process each (query, document) pair through a full transformer, requiring one forward pass per candidate. For 100M documents, this is infeasible. Bi-encoders encode documents offline and compute only the query embedding at serving time, enabling sub-millisecond ANN search."}, {"question": "Why is the query-document asymmetry problem critical for e-commerce semantic search?", "options": ["Queries and documents always have the same structure", "Queries are 2-5 word free text while documents are structured with title, description, and attributes, so using the same encoder naively produces poor results", "Document length does not affect embedding quality", "Queries always contain product names"], "correct": 1, "explanation": "A 3-word query and a 500-word product description encoded by the same model produce very different quality embeddings. Solutions include separate encoders for queries and documents, prefix tokens (E5 approach), asymmetric truncation, or ColBERT late interaction for fine-grained token-level matching."}, {"question": "What is the recommended batch size for contrastive learning of dense retrieval models and why?", "options": ["Batch size 16 is sufficient", "256-1024 to provide enough in-batch negatives for effective contrastive learning", "Batch size 1 for maximum gradient diversity", "Batch size does not affect contrastive learning"], "correct": 1, "explanation": "Contrastive learning with in-batch negatives needs large batches because each query gets B-1 negatives from other items in the batch. With small batches (16), there are too few negatives and the training signal is weak. Large batches (256-1024) provide diverse, informative negatives."}, {"question": "What index architecture is recommended for a 500M product catalog with 1024-dimensional embeddings?", "options": ["Exact brute-force search for maximum recall", "ScaNN or FAISS IVF-PQ with 256 shards for the memory/latency tradeoff, achieving ~15ms total retrieval latency", "HNSW with a single index for simplicity", "No indexing, compute embeddings at query time"], "correct": 1, "explanation": "500M x 1024 x 4 bytes = ~2TB of raw vectors. IVF-PQ compresses this to ~200GB with 93% recall, while ScaNN achieves ~300GB with 96% recall. With 256 shards queried in parallel, total retrieval latency is ~15ms including 5ms query encoding and 10ms ANN search."}, {"question": "What is the most common mistake when deploying semantic search for e-commerce?", "options": ["Using too large an embedding dimension", "Ignoring exact-match queries like brand names and SKUs by running pure semantic search instead of hybrid BM25 + dense retrieval", "Training the model for too many epochs", "Using a pre-trained model without fine-tuning"], "correct": 1, "explanation": "Exact-match queries like iPhone 15 Pro Max 256GB or product SKUs are best served by keyword search. Pure semantic search may return similar but wrong products. Always run hybrid search combining BM25 for exact matching with dense retrieval for semantic understanding."}]'></div>
