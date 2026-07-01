# Retrieval Strategies

## TL;DR

Retrieval strategies determine *how* you find relevant documents for a given query. **Dense retrieval** uses embedding similarity (semantic), **sparse retrieval** uses term-frequency matching like BM25 (lexical), and **hybrid retrieval** combines both. Dense excels at semantic understanding but misses exact keyword matches; sparse is the opposite. Hybrid retrieval (RRF or learned fusion) is the production default for most RAG systems because it covers both failure modes.

## Intuition

Imagine searching a library for books about "canine companions." A **sparse** searcher (BM25) walks the shelves looking for books whose titles or text contain the exact words "canine" or "companions" — it would miss a book titled "Dog Training Guide" even though it's highly relevant. A **dense** searcher (embeddings) understands that "canine companions" and "dog training" are semantically similar and would find it. But the dense searcher might also return a book about "wolf pack behavior" because "canine" is close to "wolf" in embedding space — the sparse searcher would never make that mistake because the exact words don't match. **Hybrid** uses both searchers and merges results, catching what each misses.

## How It Works

### Sparse Retrieval (BM25)

BM25 is a term-frequency-based scoring function. It ranks documents by how often query terms appear, weighted by their rarity (IDF) and document length.

**BM25 score** for query $q$ and document $d$:

$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

where:
- $f(t, d)$ = term frequency of $t$ in document $d$
- $|d|$ = document length, $\text{avgdl}$ = average document length
- $k_1 \approx 1.2$, $b \approx 0.75$ (standard defaults)
- $\text{IDF}(t) = \log \frac{N - n(t) + 0.5}{n(t) + 0.5}$

**Pros**: No embedding model needed, exact keyword match, fast (inverted index).
**Cons**: No semantic understanding, vocabulary mismatch problem.

### Dense Retrieval

Embed the query and all documents, then find the $k$ nearest vectors by cosine similarity or dot product.

**Pros**: Semantic understanding, handles synonyms and paraphrases.
**Cons**: Misses exact keyword matches (rare terms, proper nouns, codes), requires an embedding model.

### Hybrid Retrieval

Combine sparse and dense results. Two common fusion methods:

**Reciprocal Rank Fusion (RRF)**:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$

where $R$ is the set of retrieval methods (e.g., BM25 + dense), $\text{rank}_r(d)$ is the rank of document $d$ in method $r$, and $k = 60$ (standard constant).

**Weighted linear combination**:

$$\text{score}(d) = \alpha \cdot \text{dense\_score}(d) + (1 - \alpha) \cdot \text{BM25\_score}(d)$$

where $\alpha \in [0, 1]$ controls the weight (typically 0.5-0.7 for dense).

### Learned Fusion (ColBERT, SPLADE)

Instead of separate retrieval + fusion, train a model that produces both sparse and dense representations:
- **SPLADE**: Learns sparse representations (like BM25 but neural) — produces term weights that can be indexed in an inverted index.
- **ColBERT**: Late-interaction model — encodes query and document tokens independently, then computes similarity as a sum of max-similarity scores.

## Key Equations

**BM25** (full formula):

$$\text{BM25}(q, d) = \sum_{t \in q} \log \frac{N - n(t) + 0.5}{n(t) + 0.5} \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

**Reciprocal Rank Fusion**:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$

**ColBERT late interaction** (MaxSim):

$$\text{score}(Q, D) = \sum_{i=1}^{|Q|} \max_{j=1}^{|D|} \mathbf{q}_i \cdot \mathbf{d}_j$$

**Dense retrieval score** (cosine similarity):

$$\text{score}(q, d) = \frac{\mathbf{e}_q \cdot \mathbf{e}_d}{||\mathbf{e}_q|| \cdot ||\mathbf{e}_d||}$$

## Code Implementation

```python
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np

# --- BM25 (Sparse) ---
corpus = [
    "RAG combines retrieval with generation to ground LLMs.",
    "Vector databases store high-dimensional embeddings.",
    "BM25 is a term-frequency-based retrieval algorithm.",
]
tokenized = [doc.lower().split() for doc in corpus]
bm25 = BM25Okapi(tokenized)

query = "what is retrieval augmented generation"
bm25_scores = bm25.get_scores(query.lower().split())

# --- Dense Retrieval ---
model = SentenceTransformer("all-MiniLM-L6-v2")
query_emb = model.encode([query])
doc_emb = model.encode(corpus)
dense_scores = (query_emb @ doc_emb.T)[0]

# --- Hybrid: Reciprocal Rank Fusion ---
def rrf(ranks: list[list[int]], k: int = 60) -> dict[int, float]:
    """Merge ranked lists using Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}
    for rank_list in ranks:
        for rank, doc_id in enumerate(rank_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return dict(sorted(scores.items(), key=lambda x: -x[1]))

# Rank by BM25 and dense
bm25_ranking = np.argsort(-bm25_scores).tolist()
dense_ranking = np.argsort(-dense_scores).tolist()

fused = rrf([bm25_ranking, dense_ranking])
print("Hybrid ranking:", fused)  # {doc_id: rrf_score}

# --- Weighted Combination ---
def weighted_hybrid(
    dense_scores: np.ndarray,
    sparse_scores: np.ndarray,
    alpha: float = 0.6,
) -> np.ndarray:
    """Normalize scores to [0,1] then combine."""
    def normalize(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-8)
    return alpha * normalize(dense_scores) + (1 - alpha) * normalize(sparse_scores)

hybrid_scores = weighted_hybrid(dense_scores, bm25_scores, alpha=0.6)
print("Hybrid scores:", hybrid_scores)
```

## Interview Angle

- **"Dense vs. sparse retrieval?"** — Dense handles semantic similarity (synonyms, paraphrases); sparse handles exact keyword matches (proper nouns, product codes, rare terms). Hybrid combines both.
- **"What is RRF?"** — Reciprocal Rank Fusion merges ranked lists without needing score normalization. For each document, sum $\frac{1}{k + \text{rank}}$ across all retrieval methods. Simple, effective, no tuning needed.
- **"When would you use only BM25?"** — When the corpus is small, queries are keyword-heavy (e.g., product search), or you can't run an embedding model due to cost/latency constraints.

## Common Follow-Up Questions

1. How do you tune the $\alpha$ weight in hybrid retrieval?
2. What is SPLADE and how does it differ from BM25?
3. How does ColBERT's late interaction differ from bi-encoder similarity?
4. How would you do hybrid search in a vector database like Qdrant?
5. When does BM25 outperform dense retrieval?

## Common Mistakes

- **Not normalizing scores before fusion.** BM25 and dense similarity scores are on different scales. Either normalize to [0,1] or use RRF (rank-based, doesn't need normalization).
- **Assuming dense is always better.** For queries with specific codes, part numbers, or exact phrases, BM25 often wins. Always benchmark on your actual query distribution.
- **Using cosine similarity for BM25.** BM25 is a term-frequency function, not a vector similarity. Don't try to compute it with vector operations.
- **Ignoring sparse retrieval entirely.** Many teams jump straight to dense retrieval and miss easy wins from hybrid search. Adding BM25 as a second retrieval path is often the highest-ROI change.
- **Not evaluating per-query-type.** Aggregate metrics can hide that dense excels on paraphrased queries but fails on keyword queries. Segment evaluation by query type.

## System Design Angle

Retrieval strategy is a key architectural decision in ML system design:

**Why hybrid is the production default**:
- Users query in diverse ways: some use natural language ("how does photosynthesis work?"), others use keywords ("photosynthesis chlorophyll electron transport"). A system that only handles one mode fails the other.
- Hybrid retrieval adds ~10ms latency (parallel BM25 + dense search + RRF merge) for a significant recall improvement (typically 5-15% over dense alone).

**Infrastructure**:
- BM25 requires an inverted index (Elasticsearch, Lucene, or a BM25 index in Weaviate/Qdrant).
- Dense requires a vector index (HNSW in Qdrant, Pinecone, etc.).
- Hybrid search in Qdrant/Weaviate runs both in parallel and merges. In Pinecone, sparse vectors are a first-class feature.
- Alternatively, run BM25 in Elasticsearch + dense in Qdrant, merge results at the application layer with RRF.

**Scaling considerations**:
- BM25 scales independently of embedding model — no GPU needed.
- Dense retrieval scales with vector DB shard count.
- At query time, both run in parallel (no added latency). RRF merge is $O(k)$ where $k$ is the number of candidates.

**Tuning strategy**:
- Start with $\alpha = 0.5$ (equal weight).
- Run offline evaluation on a labeled retrieval dataset.
- Tune $\alpha$ via grid search (typically 0.5-0.7 for dense is optimal).
- For production: log retrieval method scores per query to detect drift.

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: Retrieval is the core step that RAG augments generation with.
- **→ [Embedding Models](embedding-models.md)**: Dense retrieval quality depends entirely on the embedding model.
- **→ [Vector Databases](vector-databases.md)**: The vector DB implements the dense search; some also support sparse (BM25) natively.
- **→ [Reranking](reranking.md)**: Retrieve with hybrid (top-20), then rerank to top-5. Reranking compensates for imprecision in both sparse and dense retrieval.
- **→ [Advanced RAG](advanced-rag.md)**: Query decomposition and HyDE change the query before retrieval; multi-hop RAG does multiple retrieval rounds.
