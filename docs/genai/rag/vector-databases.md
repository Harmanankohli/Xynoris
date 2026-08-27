---
title: Vector Databases
tags:
  - genai
  - rag
  - vector-databases
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Vector Databases

## TL;DR

Vector databases make approximate nearest neighbor search fast enough for production RAG — you can search millions of vectors in milliseconds. The choice between Pinecone, Weaviate, Qdrant, pgvector, and FAISS depends on your latency, cost, filtering, and operational complexity constraints. There's no single best option; the right choice depends on your team's infrastructure and scaling needs.

```mermaid
erDiagram
    VECTOR_STORE ||--o{ COLLECTION : contains
    COLLECTION ||--o{ DOCUMENT : has
    DOCUMENT ||--|| EMBEDDING : encoded_as
    DOCUMENT }o--|| METADATA : has
    COLLECTION {
        string id PK
        string name
        int vector_dimension
        string distance_metric
    }
    DOCUMENT {
        string id PK
        string collection_id FK
        string text
        timestamp created_at
    }
    EMBEDDING {
        string doc_id PK FK
        float_array vector
        string model_name
    }
    METADATA {
        string doc_id PK FK
        string source
        string author
        date publish_date
        float relevance_score
    }
```

## Intuition

A vector database is like a library organized by meaning rather than alphabetically. In a regular library (SQL database), you find books by exact title or author. In a vector library, you walk in and say "I'm looking for something like *this*" — and the librarian shows you the closest matches. The challenge is doing this fast when the library has millions of books in a 1536-dimensional space. Vector databases use clever indexing tricks (like locality-sensitive hashing or graph-based search) to avoid checking every single book.

=== "HNSW"

    **Approach:** Hierarchical multi-layer graph — nodes are vectors, edges connect nearby vectors. Search starts at the coarse top layer and descends to finer layers.

    - **Query speed:** Fast — ~1ms for 1M vectors
    - **Recall:** High — >95%
    - **Memory:** High (stores graph + vectors)
    - **Index build:** Slow
    - **Used by:** Qdrant, Weaviate, pgvector

=== "IVF"

    **Approach:** Inverted File Index — partition vectors into $k$ clusters via k-means. At query time, only search the nearest clusters.

    - **Query speed:** Fast
    - **Recall:** Lower than HNSW
    - **Memory:** Efficient
    - **Index build:** Fast
    - **Training:** Required (k-means clustering)
    - **Used by:** FAISS, pgvector

=== "Quantization (SQ/PQ)"

    **Approach:** Compress vectors by quantizing each dimension (SQ) or splitting into sub-vectors and quantizing each (PQ).

    - **Memory reduction:** 4-8x dramatic reduction
    - **Recall:** Lossy — reduced
    - **Trade-off:** Great for memory-constrained scenarios
    - **Used by:** FAISS (often combined with IVF as `IVF-PQ`)

=== "Database Comparison"

    | Feature | Pinecone | Weaviate | Qdrant | pgvector | FAISS |
    |---------|----------|----------|--------|----------|-------|
    | Type | Managed SaaS | Open-source/Cloud | Open-source/Cloud | Postgres ext. | Library |
    | ANN Algorithm | Proprietary | HNSW | HNSW | IVFFlat/HNSW | IVF, HNSW, PQ |
    | Filtering | Pre-filter | Post-filter | In-filter (best) | SQL WHERE | Manual |
    | Hybrid Search | Sparse+Dense | BM25+Dense | Sparse+Dense | Via SQL | No |
    | Max Vectors | Billions | Billions | Billions | Millions | Billions |
    | Latency (1M vec) | ~5-15ms | ~5-20ms | ~2-10ms | ~10-50ms | ~1-5ms |
    | Operational | Zero | Moderate | Moderate | Low | N/A |

    **Filtering approaches:**
    - **Pre-filtering:** Filter first, then search — reduces search space but may miss results
    - **Post-filtering:** Search first, then filter — may return fewer than $k$ results
    - **In-filtering:** Interleave filtering with graph traversal (Qdrant, best quality)

## Key Equations

**HNSW search complexity**:

$$O(\log N) \text{ per query (average case)}$$


with an edge factor $M$ (number of connections per node, typically 16-64).

**IVF search complexity**:

$$O\left(\frac{N}{k} \cdot D + k \cdot D\right)$$


where $k$ is the number of clusters searched (nprobe), $N$ is total vectors, $D$ is dimensionality.

**Recall@k** (measures ANN quality vs. exact search):

$$\text{Recall@}k = \frac{|\text{ANN top-}k \cap \text{exact top-}k|}{k}$$


???+ eli5 "🧸 Explain Like I'm 5"
    A vector database finds near-neighbors fast instead of checking every item. Picture a library of a million books where you need the 10 most relevant; scanning all of them is far too slow, so **ANN** uses clever indexing like **HNSW** — a multi-layer map that jumps to nearby books in milliseconds. **Recall@k** then checks how many of the ANN's top picks match a perfect exhaustive search: out of k answers, if 9 of 10 agree, recall is 0.9. It's a thousand times faster and close enough for nearly every real use.

**PQ compression ratio**: If each sub-vector is quantized to 8 bits and there are $M$ sub-vectors:

$$\text{compressed size} = M \text{ bytes per vector (vs. } 4D \text{ bytes for float32)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


Product quantization compresses vectors by encoding sub-vector residuals into compact codes.

## Code Implementation

```python
# --- Qdrant (open-source, recommended for self-hosted) ---
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

client = QdrantClient(":memory:")  # In-memory for demo; use URL for production

client.create_collection(
    collection_name="docs",
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# Insert vectors with metadata
client.upsert(
    collection_name="docs",
    points=[
        PointStruct(id=1, vector=[0.1] * 384, payload={"source": "wiki", "text": "RAG overview"}),
        PointStruct(id=2, vector=[0.9] * 384, payload={"source": "paper", "text": "Attention is all you need"}),
    ],
)

# Search with metadata filter
from qdrant_client.models import Filter, FieldCondition, MatchValue

results = client.query_points(
    collection_name="docs",
    query=[0.1] * 384,
    query_filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value="wiki"))]),
    limit=3,
)
for point in results.points:
    print(point.id, point.score, point.payload)

# --- pgvector (for teams already on Postgres) ---
# CREATE EXTENSION vector;
# CREATE TABLE docs (id SERIAL, embedding vector(384), content TEXT, source TEXT);
# CREATE INDEX ON docs USING hnsw (embedding vector_cosine_ops);
# SELECT * FROM docs ORDER BY embedding <=> '[0.1, 0.2, ...]'::vector LIMIT 5;
```

## Interview Angle

- **"Which vector database would you choose?"** — Start with constraints: team already has Postgres? Use pgvector. Need managed service? Pinecone. Need hybrid search + open-source? Weaviate or Qdrant. Need maximum performance? Qdrant or FAISS (if in-memory is OK).
- **"How does ANN search work?"** — Explain HNSW: multi-layer graph, greedy search from top layer down, $O(\log N)$ query time. Mention the quality/speed knob (`ef_search`).
- **"How do you handle filtering?"** — Discuss pre vs. post vs. in-filtering tradeoffs. Pre-filtering can miss results; post-filtering may return fewer than $k$; in-filtering (Qdrant) is best quality but more complex.

## Common Follow-Up Questions

1. How do you tune HNSW parameters (`M`, `ef_construction`, `ef_search`)?
2. How do you handle vector database scaling as the corpus grows?
3. What's the difference between cosine similarity, dot product, and L2 distance? When do you use each?
4. How do you handle embedding model upgrades in the vector DB?
5. How would you implement multi-tenancy in a vector database?

## Common Mistakes

- **Using exact search for production.** FAISS flat index gives perfect recall but is $O(N)$. Use HNSW or IVF for anything over 100K vectors.
- **Ignoring metadata filtering.** Pure vector search without filters often returns irrelevant results from the wrong document set or time period.
- **Not measuring recall.** ANN is *approximate* — measure Recall@k against a brute-force baseline to ensure your index parameters are good enough.
- **Over-provisioning dimensions.** Using 3072-dimensional embeddings when 1024 would suffice wastes storage and increases latency. Test the quality/speed tradeoff.
- **Treating the vector DB as the source of truth.** The vector DB is a search index. Store raw documents and metadata in a primary database (Postgres, S3). The vector DB can always be rebuilt.

## System Design Angle

The vector database is a critical component in the retrieval layer of any RAG system. Design decisions:

**Choice of engine**: 
- Early-stage / small team: pgvector (piggyback on existing Postgres, zero extra infra).
- Mid-stage / need hybrid search: Qdrant or Weaviate (open-source, self-hostable, good filtering).
- Enterprise / managed: Pinecone (zero ops, but vendor lock-in and per-query cost).

**Index architecture**:
- **Collection per tenant** (strong isolation, more collections to manage) vs. **shared collection with metadata filter** (simpler, but filter performance varies).
- For multi-tenant SaaS: shared collection with tenant_id filter + HNSW index. Test filter performance at your tenant count.

**Scaling**:
- Horizontal: Shard by tenant or document category. Each shard is an independent vector index.
- Vertical: Increase `ef_search` for better recall at the cost of latency.
- Replication: 2-3 replicas for read-heavy workloads.

**Freshness**:
- Batch indexing (nightly): simple, consistent, but stale.
- Real-time (CDC): Embed on write, upsert to vector DB immediately. Higher cost, but current.
- Hybrid: Real-time for hot data, batch for cold archival data.

**Cost model**:
- Pinecone: ~$70/month per 1M vectors (p1 pod) + per-query cost.
- Qdrant Cloud: ~$30-100/month depending on RAM/CPU.
- Self-hosted Qdrant/Weaviate: compute cost only (~$200-500/month for 10M vectors on a dedicated machine).
- pgvector: Marginal cost if you already run Postgres.

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: The vector DB is the retrieval engine in the RAG pipeline.
- **→ [Embedding Models](embedding-models.md)**: The embedding dimension determines vector DB index configuration.
- **→ [Retrieval Strategies](retrieval-strategies.md)**: Dense search uses vector similarity; hybrid search adds BM25.
- **→ [Reranking](reranking.md)**: Retrieve from vector DB with top-20, then rerank to top-5.
- **→ [Advanced RAG](advanced-rag.md)**: Multi-hop RAG and graph RAG may use the vector DB as one of several retrieval sources.
- **→ [Federated / Privacy-Preserving RAG](federated-privacy-rag.md)**: Per-tenant isolation, row-level security, and encrypted retrieval patterns for the vector DB.
- **→ [Streaming / Real-Time RAG](streaming-real-time-rag.md)**: Incremental indexing, blue-green index deployment, and hot/cold architectures for the vector DB.

<div class="comparison-table" data-rows='[
  {"Dimension":"Type","FAISS":"In-memory library","pgvector":"Postgres extension","Qdrant":"Dedicated VDB","Weaviate":"Dedicated VDB","Pinecone":"Managed cloud VDB"},
  {"Dimension":"Persistence","FAISS":"None (RAM only)","pgvector":"Postgres WAL","Qdrant":"Disk-based","Weaviate":"Disk-based","Pinecone":"Cloud-managed"},
  {"Dimension":"Metadata filtering","FAISS":"None","pgvector":"Full SQL","Qdrant":"In-filter (best)","Weaviate":"Good","Pinecone":"Post-filter"},
  {"Dimension":"Practical scale","FAISS":"~100M (RAM-bound)","pgvector":"Millions","Qdrant":"Billions","Weaviate":"Billions","Pinecone":"Billions"},
  {"Dimension":"Self-hosted","FAISS":"Yes","pgvector":"Yes","Qdrant":"Yes","Weaviate":"Yes","Pinecone":"No"},
  {"Dimension":"Hybrid search","FAISS":"No","pgvector":"Via FTS","Qdrant":"Native","Weaviate":"Native","Pinecone":"Native (recent)"},
  {"Dimension":"Operations overhead","FAISS":"None (library)","pgvector":"Postgres ops","Qdrant":"Docker/K8s","Weaviate":"Docker/K8s","Pinecone":"Zero ops"},
  {"Dimension":"Cost","FAISS":"Free","pgvector":"Postgres cost","Qdrant":"Open-source","Weaviate":"Open-source","Pinecone":"~$70/M vectors/mo"},
  {"Dimension":"Best for","FAISS":"Prototyping","pgvector":"Existing Postgres","Qdrant":"Production self-hosted","Weaviate":"Complex schemas","Pinecone":"Zero-ops cloud"}
]'></div>

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the average-case query complexity of HNSW search?", "options": ["O(N)", "O(N log N)", "O(log N)", "O(N / k)"], "correct": 2, "explanation": "HNSW achieves O(log N) average-case query time by navigating a multi-layer graph structure, starting from coarse layers and descending to finer ones. This makes it suitable for production systems with millions of vectors."}, {"question": "What is the key difference between pre-filtering, post-filtering, and in-filtering in vector databases?", "options": ["Pre-filtering is faster, post-filtering is more accurate, in-filtering uses no filters", "They differ in when metadata filters are applied relative to the vector similarity search", "Pre-filtering works only with HNSW, post-filtering only with IVF", "In-filtering requires exact nearest neighbor search, not ANN"], "correct": 1, "explanation": "Pre-filtering applies metadata filters before vector search (may miss results), post-filtering applies them after (may return fewer than k results), and in-filtering interleaves filtering with graph traversal for the best quality. Qdrant implements in-filtering natively."}, {"question": "Which of the following is a library, not a database?", "options": ["Qdrant", "Pinecone", "FAISS", "Weaviate"], "correct": 2, "explanation": "FAISS (Facebook AI Similarity Search) is an in-memory library for efficient similarity search, not a standalone database. It has no persistence, no client-server mode, and no built-in metadata filtering. Pinecone, Qdrant, and Weaviate are full vector database systems."}, {"question": "Why should the vector DB not be treated as the source of truth?", "options": ["Vector databases have weaker consistency guarantees than relational databases", "Vector databases are too slow for write-heavy workloads", "The vector DB is a search index that can always be rebuilt from the raw documents stored elsewhere", "Vector databases do not support transactions"], "correct": 2, "explanation": "The vector DB is a derived search index built from raw documents. Store the source documents and metadata in a primary database like Postgres or S3. If the vector DB is corrupted or needs re-indexing with a new embedding model, you can always rebuild it from the source."}, {"question": "What is the practical maximum vector count for pgvector compared to dedicated vector databases?", "options": ["Billions, same as Qdrant", "Millions (practical limit), while dedicated DBs handle billions", "Thousands only", "It depends entirely on the Postgres version"], "correct": 1, "explanation": "pgvector can technically store many vectors but practical performance degrades significantly beyond millions due to its Postgres architecture. Dedicated vector databases like Qdrant, Weaviate, and Pinecone are designed to handle billions of vectors with optimized indexing."}]'></div>
<div class="flashcard-deck" data-deck-id="vector-databases" data-cards='[{"front": "What is a vector database and why is it needed for RAG?", "back": "A vector database enables fast approximate nearest neighbor (ANN) search over millions of embeddings, returning results in milliseconds. Without it, exhaustive search over large vector collections is too slow for production RAG."}, {"front": "What is HNSW and why is it popular?", "back": "Hierarchical Navigable Small World graphs: multi-layer graph where nodes are vectors and edges connect nearby vectors. Search starts at the top (coarse) layer and descends to finer layers. Offers fast query (~1ms for 1M vectors) with high recall."}, {"front": "How does IVF (Inverted File Index) work?", "back": "Vectors are clustered into K clusters during indexing. At query time, the nearest N clusters are searched exhaustively. IVF trades some recall for speed by limiting search to relevant clusters."}, {"front": "What factors determine the choice between vector databases?", "back": "Latency requirements, cost constraints, filtering capabilities (metadata filtering during search), operational complexity (self-hosted vs managed), scalability needs, and ecosystem integration with existing infrastructure."}, {"front": "How does Product Quantization (PQ) reduce memory usage?", "back": "Vectors are split into sub-vectors, each quantized independently into a codebook. Instead of storing full 768-bit vectors, you store codes (e.g., 64-bit), reducing memory by 10x. Slightly reduces search accuracy due to compression."}, {"front": "What is the difference between approximate and exact nearest neighbor search?", "back": "Exact search compares the query against every vector (O(N*D)), guaranteed correct but slow for millions. ANN search uses index structures to find most similar vectors very quickly, trading a small amount of recall for massive speed gains."}]'></div>


