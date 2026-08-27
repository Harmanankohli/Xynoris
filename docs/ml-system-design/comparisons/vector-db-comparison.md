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


Most teams don't need a vector database — below 100K vectors, brute-force NumPy is faster. When you do, **Pinecone** is the easiest managed path, **Qdrant** the best self-hosted option, **Milvus** handles billion-scale, and **pgvector** is a no-brainer if you already run PostgreSQL. **FAISS** is a library, not a database — fastest for pure ANN but no persistence or filtering. Know the difference. ???+ eli5 "🧸 Explain Like I'm 5"
    A vector database stores embeddings — number arrays representing meaning — and finds similar ones fast. "Find products similar to this image" translates to: encode the image into numbers, search the vector database for nearby number arrays.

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
