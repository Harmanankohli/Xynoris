---
title: "Vector Database Comparison"
tags:
  - ml-system-design
  - comparisons
  - vector-database
  - "difficulty: intermediate"
  - "company: meta"
  - "company: google"
last_reviewed: 2026-07
---

# Vector Database Comparison

## TL;DR

Most teams don't need a vector database — below 100K vectors, brute-force NumPy is faster. When you do, **Pinecone** is the easiest managed path, **Qdrant** the best self-hosted option, **Milvus** handles billion-scale, and **pgvector** is a no-brainer if you already run PostgreSQL. **FAISS** is a library, not a database — fastest for pure ANN but no persistence or filtering. Know the difference.

???+ eli5 "🧸 Explain Like I'm 5"
    A vector database stores embeddings — number arrays representing meaning — and finds similar ones fast. "Find products similar to this image" translates to: encode the image into numbers, search the vector database for nearby number arrays. At small scales, a simple list search works; at millions of vectors, you need index structures (HNSW, IVF) to search in milliseconds. Pinecone, Qdrant, and pgvector are popular options with different tradeoffs for managed vs self-hosted.

=== "Managed (Pinecone, Weaviate Cloud)"

    **Pinecone:** Fully managed, billions-scale, metadata filters, usage-based pricing — best for quick start
    **Weaviate:** Both managed and self-host, hybrid search (BM25 + vector), multi-tenancy

    **Pros:** Zero ops, auto-scaling, built-in monitoring
    **Cons:** Usage costs at scale, vendor lock-in, limited customization

<div class="comparison-table" data-rows='[
  {"Dimension":"Managed","Pinecone":"Yes","Qdrant":"No (self-host)","Weaviate":"Both","Milvus":"Both","pgvector":"PostgreSQL ext.","FAISS":"Library"},
  {"Dimension":"Filtering","Pinecone":"Metadata filters","Qdrant":"Advanced","Weaviate":"Hybrid (vector + keyword)","Milvus":"Advanced","pgvector":"SQL WHERE","FAISS":"None"},
  {"Dimension":"Hybrid search","Pinecone":"Yes","Qdrant":"Yes","Weaviate":"Native (BM25 + vector)","Milvus":"Yes","pgvector":"Yes (with FTS)","FAISS":"No"},
  {"Dimension":"Scale","Pinecone":"Billions","Qdrant":"Millions","Weaviate":"Millions","Milvus":"Billions","pgvector":"Millions","FAISS":"Billions"},
  {"Dimension":"Multi-tenancy","Pinecone":"Yes","Qdrant":"Yes","Weaviate":"Yes","Milvus":"Yes","pgvector":"Schema-based","FAISS":"No"},
  {"Dimension":"Cost","Pinecone":"Usage-based","Qdrant":"Free (self-host)","Weaviate":"Both","Milvus":"Free (self-host)","pgvector":"Free","FAISS":"Free"},
  {"Dimension":"Best for","Pinecone":"Quick start, managed","Qdrant":"Self-hosted, advanced","Weaviate":"Hybrid search","Milvus":"Largest scale","pgvector":"Already using PG","FAISS":"Research, pure ANN"}
]'></div>

    **Qdrant:** Self-hosted, advanced filtering, millions scale, free
    **Milvus:** Self-hosted or managed, billions scale, advanced filtering, free self-host
    **pgvector:** PostgreSQL extension, SQL WHERE filtering, free — best if already using PG
    **FAISS:** Library (not a DB), billions scale, no filtering, free — best for research/pure ANN

    **Pros:** Full control, no per-query cost, flexible customization
    **Cons:** Ops burden, scaling responsibility, monitoring setup

=== "When to Choose"

    **ANN algorithm comparison:**

    | Algorithm | Recall | Latency | Memory | Best For |
    |-----------|--------|---------|--------|----------|
    | HNSW | 95–99% | Low | High | General use, high recall |
    | IVF-PQ | 85–95% | Low | Low | Large datasets, memory-constrained |
    | ScaNN | 95–99% | Lowest | Medium | Latency-critical apps |

    **Decision flowchart:**

    ```mermaid
    graph TD
        A[Need vector search?] --> B{How many vectors?}
        B -->|<100K| C[Brute force — no DB needed]
        B -->|100K–10M| D{Need filtering?}
        B -->|>10M| E{Budget for managed?}
        D -->|Yes| F{Using PostgreSQL?}
        D -->|No| G[FAISS]
        F -->|Yes| H[pgvector]
        F -->|No| I[Qdrant]
        E -->|Yes| J[Pinecone]
        E -->|No| K[Milvus]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **When NOT to use a vector DB:**
    - <100K vectors — brute-force NumPy is faster
    - Keyword search only — Elasticsearch BM25 is better
    - Exact search required — ANN is approximate
    - Simple similarity — cosine similarity on one machine

```mermaid
quadrantChart
    title Vector DB: Scale vs Cost
    x-axis "Lower Cost" --> "Higher Cost"
    y-axis "Smaller Scale" --> "Larger Scale"
    quadrant-1 "Managed (Pinecone, Weaviate Cloud) (Larger scale, Higher cost)"
    quadrant-2 "Hybrid (Best of both)"
    quadrant-3 "Self-hosted (Milvus, Qdrant) (Smaller scale, Lower cost)"
    quadrant-4 "None (Smallest scale, Lowest cost)"
    "FAISS": [0.1, 0.2]
    "pgvector": [0.2, 0.35]
    "Qdrant": [0.4, 0.5]
    "Milvus": [0.5, 0.85]
    "Pinecone": [0.8, 0.9]
```

!!! info "What Interviewers Want to Hear"
    - You understand ANN algorithms (HNSW vs. IVF-PQ trade-offs)
    - You can choose based on scale, filtering needs, and infrastructure
    - You know when NOT to use a vector DB (small datasets, keyword search)
    - You've thought about hybrid search (vector + keyword)

**Common question phrasings:**

- "You're building a RAG system with 10M documents. How do you choose your vector store?"
- "What's the difference between HNSW and IVF-PQ?"
- "When would you use pgvector instead of a dedicated vector database?"

## Connections

- **Prerequisite:** [Vector Databases](../../genai/rag/vector-databases.md) — how vector DBs work
- **Related:** [Embedding Infrastructure](../infrastructure/embedding-infrastructure.md) — embedding pipeline design
- **Related:** [RAG Fundamentals](../../genai/rag/rag-fundamentals.md) — RAG architecture
- **Related:** [ANN Search (from scratch)](../../coding/genai-from-scratch/vector-search.md) — implementing ANN
- **Next:** [Feature Store Comparison](feature-store-comparison.md) — feature serving

## Knowledge Check

<div class="quiz" data-questions='[
  {
    "question": "When should you NOT use a vector database?",
    "options": [
      "Always — vector DBs are always useful",
      "When you have fewer than100K vectors — brute-force is simpler and faster",
      "When you need similarity search",
      "When you have embeddings"
    ],
    "correct": 1,
    "explanation": "For small datasets (<100K vectors), brute-force NumPy cosine similarity is faster and simpler than deploying a vector database."
  },
  {
    "question": "What is the main advantage of HNSW over IVF-PQ?",
    "options": [
      "Lower memory usage",
      "Higher recall (95-99%) with low latency",
      "Faster build time",
      "Exact search"
    ],
    "correct": 1,
    "explanation": "HNSW achieves95-99% recall with low query latency by building a hierarchical graph. IVF-PQ uses less memory but sacrifices recall (85-95%)."
  },
  {
    "question": "Which vector database is best when you already use PostgreSQL?",
    "options": [
      "Pinecone",
      "pgvector — it&#39;s a PostgreSQL extension, no additional infrastructure needed",
      "Milvus",
      "FAISS"
    ],
    "correct": 1,
    "explanation": "pgvector adds vector search to PostgreSQL as an extension — no additional infrastructure, no data movement, and SQL-compatible filtering."
  },
  {
    "question": "What is hybrid search in vector databases?",
    "options": [
      "Searching both vectors and metadata",
      "Combining vector similarity search with keyword (BM25) search",
      "Searching multiple vector databases",
      "Using both CPU and GPU"
    ],
    "correct": 1,
    "explanation": "Hybrid search combines semantic (vector) search with lexical (keyword/BM25) search, often using reciprocal rank fusion to merge results."
  },
  {
    "question": "Which vector database handles the largest scale?",
    "options": [
      "pgvector",
      "Qdrant",
      "Milvus — designed for billion-scale vector search",
      "FAISS"
    ],
    "correct": 2,
    "explanation": "Milvus is designed for billion-scale vector search with distributed architecture, making it the best choice for the largest datasets."
  }
]'></div>

<div class="flashcard-deck" data-deck-id="vector-db-comparison" data-cards='[{"front": "When should you NOT use a vector database?", "back": "When you have fewer than 100K vectors \u2014 brute-force NumPy is simpler and faster."}, {"front": "What is the main advantage of HNSW over IVF-PQ?", "back": "Higher recall (95-99%) with low latency, though it uses more memory."}, {"front": "Which vector database is best when you already use PostgreSQL?", "back": "pgvector \u2014 it adds vector search as a PostgreSQL extension with no additional infrastructure."}, {"front": "What is hybrid search in vector databases?", "back": "Combining vector similarity search with keyword (BM25) search, often using reciprocal rank fusion to merge results."}, {"front": "Which vector database handles the largest scale?", "back": "Milvus \u2014 designed for billion-scale vector search with distributed architecture."}, {"front": "What are the trade-offs between HNSW and IVF-PQ algorithms?", "back": "HNSW gives higher recall (95-99%) with more memory; IVF-PQ uses less memory but sacrifices recall (85-95%)."}]'></div>
