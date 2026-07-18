---
title: Embedding Infrastructure
tags:
  - ml-system-design
  - infrastructure
  - embeddings
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Embedding Infrastructure

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Feature Platforms](feature-platforms.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Embedding infrastructure is the system that converts text, images, or user profiles into dense vectors and keeps those vectors up to date for billions of items. When you search "red sneakers," the system converts your query into a vector and finds the catalog items whose vectors are closest. The engineering challenge is keeping a 100M-item vector index fresh as new products are added, without rebuilding the whole index every time.

## Why Embedding Infrastructure

Embeddings are dense vector representations of data (text, images, users, items) that capture semantic meaning. They power nearly every modern ML application:

| Application | Embedding Type | Usage |
|-------------|---------------|-------|
| **Search** | Text embeddings | Query-document similarity |
| **Recommendations** | User + item embeddings | Collaborative filtering, two-tower models |
| **RAG** | Document chunks | Retrieve relevant context for LLMs |
| **Deduplication** | Any modality | Find near-duplicates in large datasets |
| **Clustering** | Any modality | Group similar items without labels |
| **Anomaly detection** | Any modality | Detect outliers by distance from cluster centers |

> Embeddings turn unstructured data into a space where "similarity" is just a dot product away.

---

## Embedding Computation

### Batch Embedding

Compute embeddings for entire datasets offline:

| Tool | Best For | Throughput |
|------|----------|------------|
| **PyTorch DataLoader + GPU** | Custom models | 10K-100K/sec per GPU |
| **Spark + UDF** | Large-scale batch | Millions/hour on cluster |
| **SageMaker Batch Transform** | Managed batch | Auto-scaling |

Use batch embedding for:
- Search index building
- Recommendation candidate generation
- Offline analysis and clustering

### Real-Time Embedding

Compute embeddings on-the-fly for incoming requests:

| Latency Target | Approach | Use Case |
|----------------|----------|----------|
| < 10ms | Pre-computed, cached | User embeddings for recommendations |
| < 50ms | Small model on CPU | Text classification |
| < 200ms | GPU inference | Image embedding |
| < 2s | LLM API call | Complex text understanding |

### Incremental Embedding

Update embeddings without recomputing everything:

```mermaid
graph LR
    NEW[New/Changed Items] --> RECOMPUTE[Re-embed Changed Items]
    EXISTING[Existing Embeddings] --> KEEP[Keep Unchanged]
    RECOMPUTE --> MERGE[Merge into Index]
    KEEP --> MERGE
    MERGE --> INDEX[Updated Index]

linkStyle default stroke:#888,stroke-width:1.5px;
```

Incremental updates are critical for large-scale systems where full re-embedding is expensive.

---

## Vector Databases

### Comparison

| Database | Type | Best For | Key Strength |
|----------|------|----------|--------------|
| **Pinecone** | Managed | Production simplicity | Fully managed, zero ops |
| **Qdrant** | Open-source | Performance + features | Rust-based, filtering |
| **Weaviate** | Open-source | Multi-modal search | Built-in vectorization |
| **Milvus** | Open-source | Massive scale | Billions of vectors |
| **pgvector** | Extension | PostgreSQL users | Familiar stack, SQL |
| **FAISS** | Library | Research, batch | Facebook's fast similarity search |
| **Chroma** | Open-source | Prototyping | Simple API, local-first |

### Selection Guide

```mermaid
graph TB
    START[Need Vector Search?] --> SCALE{Scale?}
    SCALE -->|< 1M vectors| PGVECTOR[pgvector<br/>simple, familiar]
    SCALE -->|1M-100M| QDRANT[Qdrant or Weaviate<br/>performance + features]
    SCALE -->|> 100M| MILVUS[Milvus or Pinecone<br/>distributed, managed]

    PGVECTOR --> FILTER{Need filtering?}
    QDRANT --> FILTER
    MILVUS --> FILTER

    FILTER -->|Heavy metadata| WEAVIATE[Weaviate<br/>object-centric]
    FILTER -->|Light metadata| QDRANT2[Qdrant<br/>payload filtering]
    FILTER -->|No filtering| FAISS[FAISS<br/>pure speed]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### pgvector

For teams already using PostgreSQL, pgvector adds vector similarity search without new infrastructure. Create a vector column, add an HNSW index, and query with cosine similarity. **Pros**: No new infrastructure, SQL interface. **Cons**: Slower than specialized vector DBs at scale.

---

## Indexing

### HNSW (Hierarchical Navigable Small World)

The most popular approximate nearest neighbor (ANN) algorithm:

| Parameter | Effect | Typical Value |
|-----------|--------|---------------|
| **M** | Max connections per node | 16-64 |
| **ef_construction** | Build-time search width | 100-500 |
| **ef_search** | Query-time search width | 50-200 |

**Trade-off**: Higher M and ef → better recall, more memory, slower build.

| M | ef_search | Recall | QPS | Memory |
|---|-----------|--------|-----|--------|
| 16 | 100 | 95% | 5000 | 1x |
| 32 | 200 | 99% | 2000 | 2x |
| 64 | 400 | 99.5% | 800 | 4x |

### IVF-PQ (Inverted File + Product Quantization)

For billions of vectors where memory is a constraint:

1. **IVF** — Partition vectors into clusters (Voronoi cells). At query time, only search the nearest clusters.
2. **PQ** — Compress vectors by quantizing sub-vectors. Reduces memory 4-8x with some recall loss.

| Vectors | HNSW Memory | IVF-PQ Memory | HNSW Recall | IVF-PQ Recall |
|---------|-------------|---------------|-------------|---------------|
| 10M | 60 GB | 10 GB | 99% | 95% |
| 1B | 6 TB | 1 TB | 99% | 95% |

### Index Building and Updates

| Strategy | When to Use | Trade-off |
|----------|-------------|-----------|
| **Full rebuild** | Batch, nightly | Best quality, expensive |
| **Incremental add** | New items arrive continuously | Fast, may degrade quality |
| **Periodic rebuild + incremental** | Production systems | Balance of freshness and quality |

---

## Freshness

### Staleness Tolerance

Different use cases tolerate different levels of embedding staleness:

| Use Case | Staleness Tolerance | Update Frequency |
|----------|-------------------|-----------------|
| **News search** | Hours | Incremental every hour |
| **Product recommendations** | Days | Batch daily |
| **Academic paper search** | Weeks | Batch weekly |
| **User profile** | Hours | Incremental on activity |

### Incremental vs. Full Re-Embedding

```mermaid
graph TB
    subgraph "Incremental"
        NEW1[New Items] --> EMBED1[Embed New Only]
        EMBED1 --> UPDATE1[Update Index]
        OLD1[Existing Items] --> UPDATE1
    end

    subgraph "Full Re-Embed"
        ALL[All Items] --> EMBED2[Embed Everything]
        EMBED2 --> REBUILD[Rebuild Index]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Incremental**: Fast, cheap, but index quality degrades over time as the embedding model and data distribution shift.

**Full rebuild**: Expensive, but maintains index quality. Schedule weekly or monthly.

---

## Multi-Modal Embeddings

Embed different modalities (text, image, audio) into the same vector space:

| Model | Modalities | Use Case |
|-------|-----------|----------|
| **CLIP** | Text + Image | Image search by text query |
| **ImageBind** | Text + Image + Audio + Video + Depth + IMU | Multi-modal search |
| **Google Vertex AI Multimodal** | Text + Image + Video | Enterprise multi-modal search |
| **ColBERT** | Text (token-level) | Fine-grained text search |

### CLIP Architecture

```mermaid
graph LR
    subgraph "Text Encoder"
        T[Text: "a sunset over mountains"] --> TE[Text Transformer]
        TE --> TV[Text Embedding<br/>512-dim]
    end

    subgraph "Image Encoder"
        I["Image: sunset photo"] --> IE[Image Transformer]
        IE --> IV[Image Embedding<br/>512-dim]
    end

    TV --> SIM[Cosine Similarity]
    IV --> SIM
    SIM --> SCORE["Score: 0.92"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

CLIP trains both encoders to produce similar embeddings for matching text-image pairs.

---

## Embedding Versioning

When you change the embedding model, all cached embeddings become invalid.

### Versioning Strategy

| Approach | Description | Downtime |
|----------|-------------|----------|
| **Blue-green** | Build new index alongside old, swap | None |
| **Shadow index** | Query both, compare, then switch | None |
| **Dual-write** | Write to both old and new index during transition | None |
| **Full rebuild** | Take system offline, rebuild | Minutes to hours |

### Model Change = Re-Indexing

```mermaid
graph TB
    OLD[Old Model v1] --> INDEX1[Index v1<br/>100M vectors]
    NEW[New Model v2] --> INDEX2[Index v2<br/>building]

    LB[Query Router] --> INDEX1
    LB -.->|shadow| INDEX2

    INDEX2 --> VALIDATE[Validate Quality]
    VALIDATE --> SWAP[Swap Primary]
    SWAP --> LB2[Query Router] --> INDEX2
    LB2 -.->|decommission| INDEX1

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Scale

### Billions of Vectors

| Scale | Architecture | Tools |
|-------|-------------|-------|
| **< 1M** | Single node | pgvector, FAISS, Qdrant |
| **1M - 100M** | Single node with good hardware | Qdrant, Weaviate, Milvus single |
| **100M - 1B** | Sharded cluster | Milvus cluster, Pinecone |
| **> 1B** | Distributed + sharded + replicated | Milvus, custom solution |

### Sharding Strategy

| Strategy | Description | Best For |
|----------|-------------|----------|
| **Hash sharding** | Shard by entity ID hash | Uniform distribution |
| **Range sharding** | Shard by embedding cluster | Locality-aware queries |
| **Replication** | Copy shards for read throughput | High QPS |

### Replication

Shards are replicated across nodes for read throughput. Read queries are load-balanced across replicas; write queries go to the primary and replicate asynchronously.

---

## Interview Angle

Embedding infrastructure comes up when discussing **search systems**, **recommendations**, **RAG**, or **similarity systems**. Key talking points:

- **Computation**: Batch for index building, real-time for queries, incremental for freshness.
- **Storage**: Vector DBs (Qdrant, Milvus, Pinecone) for production, pgvector for simplicity.
- **Indexing**: HNSW for most use cases, IVF-PQ for billions of vectors with memory constraints.
- **Versioning**: Embedding model change requires full re-index — plan for blue-green deployment.
- **Scale**: Sharding + replication for billions of vectors.

---

## Common Follow-Up Questions

1. **How do you evaluate embedding quality?**

   Retrieval metrics: recall@K (do the K nearest neighbors include relevant items?), MRR (mean reciprocal rank), and NDCG.
2. **HNSW vs. IVF-PQ — when to use which?**

   HNSW for < 100M vectors where memory is available. IVF-PQ for > 100M vectors or memory-constrained environments.
3. **How do you handle embedding drift?**

   Monitor retrieval quality metrics over time. If recall drops, re-embed with the current model.
4. **Can you mix embedding models in one index?**

   No — vectors from different models are not comparable. Use separate indexes or re-embed everything with one model.

See also: [Context Windows & Embedding Comparisons](../../genai/llm-internals/context-windows.md)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary trade-off when increasing HNSW M and ef_search parameters?", "options": ["Lower recall but faster build time", "Higher recall but more memory and slower queries", "Lower memory usage but worse recall", "No trade-off — higher values are always better"], "correct": 1, "explanation": "Higher M (max connections per node) and ef_search (query-time search width) improve recall but increase memory usage and reduce QPS. For example, M=32/ef_search=200 gives 99% recall at 2000 QPS with 2x memory, while M=16/ef_search=100 gives 95% recall at 5000 QPS with 1x memory."}, {"question": "When should you choose IVF-PQ over HNSW for vector indexing?", "options": ["Always — IVF-PQ is superior in all cases", "When you have more than 100M vectors or are memory-constrained", "When you need the highest possible recall", "When your vectors are less than 128 dimensions"], "correct": 1, "explanation": "IVF-PQ is preferred for billions of vectors or memory-constrained environments. It partitions vectors into clusters (IVF) and compresses sub-vectors (PQ), reducing memory 4-8x with some recall loss. HNSW is better for smaller datasets where memory is available."}, {"question": "What happens when you change the embedding model for a production system?", "options": ["Nothing — existing embeddings remain valid", "All cached embeddings become invalid and require full re-indexing with blue-green deployment", "Only new embeddings use the new model", "The system automatically maps old embeddings to the new space"], "correct": 1, "explanation": "Vectors from different embedding models are not comparable. When you change the model, you must re-embed everything and rebuild the index. Blue-green deployment (build new index alongside old, swap when ready) ensures zero downtime during the transition."}, {"question": "What is the recommended vector database choice for teams already using PostgreSQL with fewer than 1M vectors?", "options": ["Pinecone for managed simplicity", "Qdrant for performance", "pgvector — adds vector similarity search without new infrastructure", "Milvus for massive scale"], "correct": 2, "explanation": "pgvector adds vector similarity search as a PostgreSQL extension — no new infrastructure needed. Create a vector column, add an HNSW index, and query with cosine similarity. It&#39;s ideal for teams with existing PostgreSQL who want to avoid operational complexity of a new system."}, {"question": "What is CLIP and how does it enable multi-modal search?", "options": ["A compression algorithm for reducing embedding dimensions", "A model that trains text and image encoders to produce similar embeddings for matching text-image pairs", "A database for storing multi-modal data", "A ranking algorithm for search results"], "correct": 1, "explanation": "CLIP trains both a text encoder and an image encoder to produce similar embeddings for matching text-image pairs. This enables searching images with text queries (and vice versa) by computing cosine similarity between text and image embeddings in the shared vector space."}]'></div>

<div class="flashcard-deck" data-deck-id="embedding-infrastructure" data-cards='[{"front": "What is the primary trade-off when increasing HNSW M and ef_search parameters?", "back": "Higher M (max connections per node) and ef_search (query-time search width) improve recall but increase memory usage and reduce QPS. M=32/ef_search=200 gives 99% recall at 2000 QPS with 2x memory vs 95% at 5000 QPS."}, {"front": "When should you choose IVF-PQ over HNSW for vector indexing?", "back": "IVF-PQ is preferred for billions of vectors or memory-constrained environments. It partitions vectors into clusters (IVF) and compresses sub-vectors (PQ), reducing memory 4-8x with some recall loss."}, {"front": "What happens when you change the embedding model for a production system?", "back": "All cached embeddings become invalid because vectors from different models are not comparable. You must fully re-embed everything and rebuild the index. Blue-green deployment ensures zero downtime during transition."}, {"front": "What is the recommended vector DB choice for teams already using PostgreSQL with fewer than 1M vectors?", "back": "pgvector - it adds vector similarity search without new infrastructure. Add a vector column, create an HNSW index, and query with cosine similarity. Simpler than dedicated vector DBs but slower at scale."}, {"front": "What are the three levels of vector index update strategies?", "back": "Full rebuild (batch, nightly - best quality, expensive), incremental add (for new items arriving continuously - fast, may degrade quality), and periodic rebuild + incremental (production systems - balances freshness and quality)."}, {"front": "How does CLIP enable multi-modal search (text to image)?", "back": "CLIP trains a text encoder and an image encoder jointly to produce similar embeddings for matching text-image pairs. A text query is encoded and the nearest image embeddings in the shared vector space are retrieved by cosine similarity."}]'></div>

