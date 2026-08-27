---
title: Retrieval Strategies
tags:
  - genai
  - rag
  - retrieval
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Retrieval Strategies

## TL;DR

Dense retrieval excels at semantic understanding but misses exact keyword matches. Sparse retrieval (BM25) catches those exact matches but lacks semantic understanding. Hybrid retrieval combines both, and RRF or learned fusion merges the results. Hybrid is the production default for most RAG systems because it covers both failure modes.

## Intuition

Imagine searching a library for books about "canine companions." A **sparse** searcher (BM25) walks the shelves looking for books whose titles or text contain the exact words "canine" or "companions" — it would miss a book titled "Dog Training Guide" even though it's highly relevant. A **dense** searcher (embeddings) understands that "canine companions" and "dog training" are semantically similar and would find it. But the dense searcher might also return a book about "wolf pack behavior" because "canine" is close to "wolf" in embedding space — the sparse searcher would never make that mistake because the exact words don't match. **Hybrid** uses both searchers and merges results, catching what each misses.

## How It Works

### Sparse Retrieval (BM25)

BM25 is a term-frequency-based scoring function. It ranks documents by how often query terms appear, weighted by their rarity (IDF) and document length.

**BM25 score** for query $q$ and document $d$:

$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    BM25 scores "how relevant is this document to the query?" For each query word, compute two
    things: IDF (rare words across the corpus score higher), and a frequency score that saturates —
    the denominator grows with f(t,d) so the 50th occurrence of a word adds almost nothing over
    the 10th. The length normalization term (1-b+b×|d|/avgdl) divides down long documents that
    match just by being big. k₁ (typically 1.2) controls saturation speed; b (0.75) controls
    length normalization strength. Sum across all query words and you get a score that rewards
    precise, repeated, rare matching words in reasonably short documents.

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

???+ eli5 "🧸 Explain Like I'm 5"
    For Hybrid Retrieval, the formula organizes many numbers into a simpler structure. It exposes size, direction, or important patterns so the model can compare examples without relying on every raw value separately.


where $R$ is the set of retrieval methods (e.g., BM25 + dense), $\text{rank}_r(d)$ is the rank of document $d$ in method $r$, and $k = 60$ (standard constant).

???+ eli5 "🧸 Explain Like I'm 5"
    RRF merges several ranked lists into one better ranking by trusting agreement. Picture two librarians answering the same question — one uses keyword search (BM25), the other understands meaning (dense retrieval) — each returning a ranked list. RRF scores every document by the points its ranks earn: a high rank in either list gives many points, and a built-in smoothing constant (set to 60 by default) narrows the gap so #1 and #2 aren't wildly different. A document that ranks well in *both* lists beats one top in just one, so combining perspectives beats either alone.

**Weighted linear combination**:

$$\text{score}(d) = \alpha \cdot \text{dense score}(d) + (1 - \alpha) \cdot \text{BM25 score}(d)$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Hybrid Retrieval, the formula makes the idea operational. It identifies the inputs, combines them in the stated order, and produces the value used by the next reasoning step.


where $\alpha \in [0, 1]$ controls the weight (typically 0.5-0.7 for dense).

### Learned Fusion (ColBERT, SPLADE)

Instead of separate retrieval + fusion, train a model that produces both sparse and dense representations:
- **SPLADE**: Learns sparse representations (like BM25 but neural) — produces term weights that can be indexed in an inverted index.
- **ColBERT**: Late-interaction model — encodes query and document tokens independently, then computes similarity as a sum of max-similarity scores.

## Key Equations

**BM25** (full formula): Scores a document by summing over query terms — each term contributes its inverse document frequency (IDF) weight times a frequency-saturating term-frequency score normalized for document length:

$$\text{BM25}(q, d) = \sum_{t \in q} \log \frac{N - n(t) + 0.5}{n(t) + 0.5} \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


**Reciprocal Rank Fusion**: Combines rankings from multiple retrieval systems by summing inverse ranks — documents appearing in the top of several lists score highest:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$


**ColBERT late interaction** (MaxSim): For each query token, find the single most similar document token and sum those max scores — each query token "finds" its best match in the document:

$$\text{score}(Q, D) = \sum_{i=1}^{|Q|} \max_{j=1}^{|D|} \mathbf{q}_i \cdot \mathbf{d}_j$$


**Dense retrieval score** (cosine similarity): Measures alignment between query and document embedding vectors — ranges from -1 (opposite directions) to 1 (identical direction):

$$\text{score}(q, d) = \frac{\mathbf{e}_q \cdot \mathbf{e}_d}{||\mathbf{e}_q|| \cdot ||\mathbf{e}_d||}$$

???+ eli5 "🧸 Explain Like I'm 5"
    The full BM25 in Key Equations makes IDF explicit: log((N-n(t)+0.5)/(n(t)+0.5)) is high
    when word t appears in few documents (n(t) small) — rare words are informative. RRF sums
    1/(k+rank(d)) across all retrieval systems: a document at rank 1 in two different rankers
    scores much higher than a document at rank 10 in only one. k=60 prevents the first-place
    bonus from being too extreme. ColBERT MaxSim Σᵢ maxⱼ qᵢ·dⱼ gives each query token credit
    for its best-matching document token — even if only two query words match well, the score is
    high. Cosine similarity for dense retrieval e_q·e_d/(‖e_q‖·‖e_d‖) compares meaning rather
    than exact words, so "car" and "automobile" match even without shared vocabulary.

Dense retrieval matches queries to documents via cosine similarity in embedding space.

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

## Walkthrough

???+ example "Step 1: Sparse Retrieval — BM25 and Exact Keyword Match"
    BM25 is a term-frequency-based scoring function that ranks documents by how often query terms appear, weighted by term rarity (IDF) and document length normalization. Parameters: k₁=1.2 controls term frequency saturation, b=0.75 controls length normalization. BM25 requires no embedding model, uses an inverted index, and runs in milliseconds. It excels at exact keyword matches: product codes, proper nouns, rare terms, and phrases where the exact wording matters. Its fundamental weakness: vocabulary mismatch — it cannot match synonyms or paraphrases. "Canine companions" will never match "dog training" because the tokens don't overlap.

??? example "Step 2: Dense Retrieval — Semantic Understanding"
    Dense retrieval embeds the query and all documents into a shared vector space using a bi-encoder embedding model, then finds the k nearest neighbors by cosine similarity or dot product. It captures semantic relationships: synonyms, paraphrases, and conceptual similarity. "Canine companions" and "dog training" are close in embedding space even with zero token overlap. Weaknesses: it misses exact keyword matches (a rare product code may not be well-represented in embedding space), requires an embedding model and vector database, and the bi-encoder's independent encoding loses the fine-grained interaction between query and document tokens.

??? example "Step 3: Hybrid Retrieval & Reciprocal Rank Fusion"
    Hybrid retrieval runs BM25 and dense search in parallel, then merges results. Reciprocal Rank Fusion (RRF) scores each document as Σ 1/(k + rankᵣ(d)) across all retrieval methods, where k=60 is a smoothing constant. RRF avoids the need for score normalization since BM25 and dense scores are on different scales. The typical α=0.5–0.7 for dense weight in linear combination. Hybrid is the production default because it covers both failure modes: dense handles semantics, sparse handles exact match. The ~10ms added latency (parallel execution + RRF merge) pays for a 5–15% recall improvement.

??? example "Step 4: Learned Fusion — SPLADE and ColBERT"
    Beyond combining independent systems, learned fusion trains a model that produces both sparse and dense representations. SPLADE learns sparse term weights (like neural BM25) that can be indexed in an inverted index — it combines the efficiency of sparse retrieval with learned relevance signals. ColBERT uses late interaction: it encodes query and document tokens independently, then computes similarity as the sum of max-similarity scores per query token (MaxSim). This is faster than a cross-encoder (document token embeddings can be pre-computed) but more accurate than a bi-encoder. ColBERT fills the gap between bi-encoder speed and cross-encoder accuracy.

??? example "Step 5: Production Tuning & Evaluation"
    Start with hybrid retrieval using RRF (α=0.6 dense, BM25 as fallback). Tune α via grid search on a labeled retrieval dataset — the optimal α depends on your query distribution. Segment evaluation by query type: dense excels on paraphrased queries, BM25 on keyword queries. Log which retrieval method contributed each result to detect distribution drift. For production infrastructure: run BM25 in Elasticsearch, dense in Qdrant/Pinecone, and merge at the application layer. Monitor per-query latency — if dense retrieval becomes slow (index growth), consider sharding the vector DB. The highest-ROI upgrade to retrieval is almost always adding a second retrieval method (hybrid) rather than optimizing a single method.

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: Retrieval is the core step that RAG augments generation with.
- **→ [Embedding Models](embedding-models.md)**: Dense retrieval quality depends entirely on the embedding model.
- **→ [Vector Databases](vector-databases.md)**: The vector DB implements the dense search; some also support sparse (BM25) natively.
- **→ [Reranking](reranking.md)**: Retrieve with hybrid (top-20), then rerank to top-5. Reranking compensates for imprecision in both sparse and dense retrieval.
- **→ [Advanced RAG](advanced-rag.md)**: Query decomposition and HyDE change the query before retrieval; multi-hop RAG does multiple retrieval rounds.
- **→ [Streaming / Real-Time RAG](streaming-real-time-rag.md)**: Incremental indexing and time-weighted retrieval for dynamic corpora.
- **→ [Federated / Privacy-Preserving RAG](federated-privacy-rag.md)**: Distributed retrieval across data silos with privacy guarantees.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary weakness of dense retrieval that sparse retrieval compensates for?", "options": ["Dense retrieval is too slow for production use", "Dense retrieval misses exact keyword matches like product codes and proper nouns", "Dense retrieval cannot handle queries longer than 512 tokens", "Dense retrieval requires an inverted index to function"], "correct": 1, "explanation": "Dense retrieval excels at semantic understanding (synonyms, paraphrases) but can miss exact keyword matches for rare terms, product codes, and proper nouns. Sparse retrieval like BM25 catches these because it matches on actual term occurrences in the document."}, {"question": "How does Reciprocal Rank Fusion (RRF) merge results from multiple retrieval methods?", "options": ["It normalizes all scores to [0,1] and takes a weighted average", "It sums 1/(k + rank) for each document across all ranked lists", "It picks the retrieval method with the highest average score and uses only that", "It trains a learned model to combine the scores"], "correct": 1, "explanation": "RRF computes a score for each document by summing 1/(k + rank) across all retrieval methods, where k is a constant (typically 60). This rank-based approach avoids the need for score normalization since BM25 and dense scores are on different scales."}, {"question": "When would BM25 alone be the better choice over hybrid retrieval?", "options": ["When the corpus is very large with millions of documents", "When queries are keyword-heavy and the corpus is small, or when embedding costs are prohibitive", "When you need semantic understanding of synonyms and paraphrases", "When the vector database supports native hybrid search"], "correct": 1, "explanation": "BM25 alone works well when queries are keyword-heavy (e.g., product search with part numbers), the corpus is small, or you cannot run an embedding model due to cost or latency constraints. It requires no GPU and uses a simple inverted index."}, {"question": "What is the typical alpha weight range for the dense component in weighted hybrid retrieval?", "options": ["0.1 to 0.3", "0.5 to 0.7", "0.9 to 1.0", "Alpha is always set to 0.5 exactly"], "correct": 1, "explanation": "The alpha weight for dense retrieval in weighted hybrid search is typically tuned between 0.5 and 0.7, meaning dense retrieval gets slightly more weight than sparse. Starting at 0.5 and tuning via grid search on a labeled evaluation dataset is the recommended approach."}, {"question": "What problem does ColBERT solve that standard bi-encoder dense retrieval does not?", "options": ["ColBERT eliminates the need for an embedding model", "ColBERT uses late interaction to capture fine-grained token-level similarity instead of compressing everything into a single vector", "ColBERT is faster than bi-encoder retrieval because it skips embedding", "ColBERT replaces BM25 entirely with no tradeoffs"], "correct": 1, "explanation": "ColBERT encodes query and document tokens independently and computes similarity as a sum of max-similarity scores across token pairs. This late interaction preserves more fine-grained information than bi-encoders, which compress entire documents into single vectors, at the cost of higher storage and slower retrieval."}]'></div>
<div class="flashcard-deck" data-deck-id="retrieval-strategies" data-cards='[{"front": "What are the main retrieval strategies in RAG?", "back": "Dense retrieval (embedding-based semantic search), sparse retrieval (BM25 keyword matching), and hybrid retrieval (combining both with reciprocal rank fusion or learned weighting)."}, {"front": "How does hybrid retrieval improve over either method alone?", "back": "Dense retrieval captures semantic similarity but misses exact keyword matches. Sparse retrieval captures exact terms but misses conceptually similar content. Hybrid combines both signals: BM25 handles tail entities and rare terms, dense handles paraphrases."}, {"front": "What is Multi-Query Retrieval and when should you use it?", "back": "Generating multiple query variations from the original question, retrieving for each, and combining results. Useful when the query is ambiguous or complex. The diversity of queries helps cover different aspects and angles of the information need."}, {"front": "How does query decomposition work in retrieval?", "back": "Breaking a complex question into simpler sub-questions, retrieving independently for each, then combining results. For example, What is the capital of the country with the largest population becomes two sub-queries."}, {"front": "What is the role of metadata filtering in retrieval?", "back": "Pre-filtering or post-filtering results based on metadata like date, source, author, or category. This narrows the search space and ensures retrieved results match contextual constraints (e.g., only documents from the last year)."}, {"front": "What is RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval)?", "back": "A retrieval strategy that builds a hierarchy of document summaries. Documents are clustered, each cluster is summarized, clusters are recursively clustered and summarized. Retrieval happens at multiple abstraction levels simultaneously."}, {"front": "How does HyDE (Hypothetical Document Embedding) work?", "back": "Generate a hypothetical ideal document that would answer the query using an LLM, embed that hypothetical document, and use its embedding for retrieval. The hypothetical document bridges the query-document embedding gap."}]'></div>


