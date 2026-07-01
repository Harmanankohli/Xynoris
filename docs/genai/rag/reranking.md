# Reranking

## TL;DR

Reranking is a post-retrieval step that re-orders the top-$k$ candidates from an initial retrieval pass using a more accurate (but slower) model. A **cross-encoder** reranker jointly encodes the query and each candidate document, producing a relevance score that's far more accurate than the bi-encoder similarity used in initial retrieval. The standard pattern: retrieve top-20 with fast bi-encoder, rerank to top-5 with cross-encoder, generate with LLM. Reranking is the single highest-ROI improvement to a naive RAG pipeline.

## Intuition

Think of hiring. The initial resume screen (bi-encoder retrieval) is fast — you scan each resume independently and keep the top 20. But you can't tell from a quick scan which candidates are truly the best. The interview (cross-encoder reranking) is slower — you sit down with each candidate and compare them against the job description in detail. You only interview 5-10 people, but the quality of your final ranking is much higher. The bi-encoder sees query and document independently; the cross-encoder sees them *together*, capturing fine-grained interactions like "this sentence in the document directly answers the query."

## How It Works

### Bi-Encoder vs. Cross-Encoder

| | Bi-Encoder | Cross-Encoder |
|---|-----------|---------------|
| Encoding | Query and document encoded independently | Query and document encoded jointly |
| Similarity | Cosine / dot product of separate embeddings | Single scalar relevance score |
| Speed | Fast (pre-compute document embeddings) | Slow (must run model per pair) |
| Accuracy | Lower (no cross-attention) | Higher (full cross-attention) |
| Use case | Initial retrieval (top-20) | Reranking (top-20 → top-5) |

A cross-encoder concatenates query and document into a single input: `[CLS] query [SEP] document [SEP]`. The model's cross-attention layers attend to both simultaneously, producing a relevance score from the `[CLS]` token.

### Reranking Pipeline

1. **Initial retrieval**: Use bi-encoder (dense) or hybrid (dense + BM25) to get top-$k_1$ candidates (typically 20-50).
2. **Rerank**: Score each candidate with a cross-encoder. Sort by cross-encoder score.
3. **Select top-$k_2$**: Take the top-$k_2$ reranked results (typically 3-5) for the LLM context.

### Popular Rerankers

| Model | Provider | Speed | Notes |
|-------|----------|-------|-------|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | HuggingFace | ~5ms/pair | Good baseline, open-source |
| `bge-reranker-v2-m3` | BAAI | ~8ms/pair | Multilingual, strong quality |
| `rerank-v3.5` | Cohere | ~50ms/pair (API) | Best quality, managed service |
| `jina-reranker-v2-base-multilingual` | Jina | ~6ms/pair | Open-source, multilingual |
| ColBERT v2 | Stanford | ~2ms/pair | Late-interaction, faster than cross-encoder |

### ColBERT: A Faster Alternative

ColBERT uses **late interaction** instead of full cross-attention. It encodes query and document tokens independently, then computes similarity as a sum of max-similarity scores:

$$\text{score}(Q, D) = \sum_{i=1}^{|Q|} \max_{j=1}^{|D|} \mathbf{q}_i \cdot \mathbf{d}_j$$

This is faster than a cross-encoder (document tokens can be pre-computed) but slower than a bi-encoder (still requires per-query interaction). It's a middle ground that's increasingly popular.

### Lost-in-the-Middle Problem

LLMs tend to pay more attention to information at the beginning and end of the context, and less to the middle. Reranking helps mitigate this by ensuring the most relevant documents are at the top (beginning) of the context window.

## Key Equations

**Cross-encoder relevance score**:

$$\text{score}(q, d) = \sigma(\mathbf{W} \cdot \text{Transformer}(\text{[CLS] } q \text{ [SEP] } d \text{ [SEP]}) + b)$$

where $\sigma$ is sigmoid and $\mathbf{W}$ is a learned projection head.

**ColBERT MaxSim** (late interaction):

$$\text{score}(Q, D) = \sum_{i=1}^{|Q|} \max_{j=1}^{|D|} \mathbf{q}_i \cdot \mathbf{d}_j$$

**Reranking effectiveness** — measured by comparing Recall@k before and after reranking:

$$\Delta\text{Recall@}k = \text{Recall@}k_{\text{after}} - \text{Recall@}k_{\text{before}}$$

Typical improvement: +5-15% Recall@5 when reranking top-20 → top-5.

**Latency cost** of reranking $n$ candidates with a cross-encoder:

$$T_{\text{rerank}} = n \cdot T_{\text{single\_pair}}$$

For $n = 20$ at 5ms/pair = 100ms total. Manageable within most latency budgets.

## Code Implementation

```python
from sentence_transformers import CrossEncoder
import numpy as np

# --- Cross-Encoder Reranking ---
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

query = "What is retrieval-augmented generation?"
candidates = [
    "RAG combines retrieval with generation to reduce hallucination in LLMs.",
    "The capital of France is Paris.",
    "Retrieval-augmented generation grounds LLM answers in external documents.",
    "Machine learning models learn patterns from data.",
    "Vector databases enable fast similarity search over embeddings.",
]

# Score each (query, document) pair
pairs = [(query, doc) for doc in candidates]
scores = reranker.predict(pairs)

# Rank by score
ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
for doc, score in ranked[:3]:
    print(f"Score: {score:.4f} | {doc}")

# --- Full Reranking Pipeline ---
def rerank_pipeline(
    query: str,
    initial_results: list[str],
    top_k_initial: int = 20,
    top_k_final: int = 5,
) -> list[str]:
    """Retrieve top-k_initial, rerank, return top-k_final."""
    # Step 1: Initial retrieval (bi-encoder, assumed done upstream)
    candidates = initial_results[:top_k_initial]

    # Step 2: Rerank with cross-encoder
    pairs = [(query, doc) for doc in candidates]
    scores = reranker.predict(pairs)

    # Step 3: Return top-k_final
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    return [doc for doc, _ in ranked[:top_k_final]]

# --- ColBERT-style late interaction (simplified) ---
def maxsim(query_embs: np.ndarray, doc_embs: np.ndarray) -> float:
    """ColBERT MaxSim: sum of max cosine similarities per query token."""
    # query_embs: (num_query_tokens, dim)
    # doc_embs: (num_doc_tokens, dim)
    similarity_matrix = query_embs @ doc_embs.T  # (q_tokens, d_tokens)
    max_per_query = similarity_matrix.max(axis=1)  # (q_tokens,)
    return max_per_query.sum()
```

## Interview Angle

- **"How do you improve RAG quality?"** — Reranking is the highest-ROI improvement. Retrieve top-20 with fast bi-encoder, rerank to top-5 with cross-encoder. Improves precision by 5-15% at ~100ms latency cost.
- **"What's the difference between a bi-encoder and cross-encoder?"** — Bi-encoders encode query and document independently (fast, lower accuracy). Cross-encoders encode them jointly with cross-attention (slow, higher accuracy). Use bi-encoder for retrieval, cross-encoder for reranking.
- **"How do you handle the latency cost of reranking?"** — Only rerank a small candidate set (20-50). Use a faster reranker (ColBERT) if needed. Batch the cross-encoder inference.

## Common Follow-Up Questions

1. How does ColBERT's late interaction compare to a cross-encoder in quality and speed?
2. Can you use an LLM as a reranker (listwise reranking)?
3. How do you handle the "lost-in-the-middle" problem after reranking?
4. What's the optimal number of candidates to retrieve before reranking?
5. How do you evaluate reranking quality independently of generation?

## Common Mistakes

- **Reranking too many candidates.** Running a cross-encoder on 100 documents takes ~500ms. Keep the candidate set to 20-50.
- **Not reranking at all.** Many teams stop at bi-encoder retrieval. Adding a reranker is often a free 5-15% improvement.
- **Using a cross-encoder for initial retrieval.** Cross-encoders are too slow for scoring every document in the corpus. Use them only as a second pass.
- **Ignoring reranker domain mismatch.** A reranker trained on MS MARCO (web passages) may underperform on medical or legal text. Fine-tune on your domain if possible.
- **Not measuring reranking lift.** Always compare retrieval quality before and after reranking. If the lift is negligible, your initial retrieval may already be good enough.

## System Design Angle

Reranking is a critical layer in the retrieval pipeline:

**Where it fits**: Query → Embedding → Vector Search (top-20) → Reranker (top-5) → LLM Generation.

**Latency budget**:
- Vector search: ~10-50ms
- Reranking 20 candidates: ~50-100ms (cross-encoder), ~20-30ms (ColBERT)
- LLM generation: ~1-3s
- Total: dominated by LLM generation. Reranking adds <10% to total latency.

**Cost model**:
- Self-hosted reranker (GPU): ~$0.001 per query (amortized GPU cost).
- API reranker (Cohere): ~$0.002 per query.
- At 1M queries/day: self-hosted = $1K/month, API = $2K/month.

**Scaling**:
- Reranker is stateless — horizontally scalable.
- Batch inference: process all 20 candidates in a single forward pass (most cross-encoder frameworks support this).
- GPU recommended for production (10x faster than CPU).

**When to skip reranking**:
- Latency-sensitive applications where every ms counts (e.g., real-time autocomplete).
- When retrieval quality is already very high (Recall@5 > 95%).
- When the candidate set is small (< 5 documents).

**Architecture**: Deploy the reranker as a separate microservice (or co-locate with the vector DB if latency is critical). Cache reranker scores for repeated queries.

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: Reranking is a post-retrieval enhancement to the RAG pipeline.
- **→ [Retrieval Strategies](retrieval-strategies.md)**: Hybrid retrieval feeds candidates to the reranker. Better initial retrieval = better reranking candidates.
- **→ [Embedding Models](embedding-models.md)**: Bi-encoders (embeddings) do initial retrieval; cross-encoders do reranking. Different architectures for different stages.
- **→ [Vector Databases](vector-databases.md)**: The vector DB returns top-$k$ candidates; the reranker refines them.
- **→ [Advanced RAG](advanced-rag.md)**: Advanced techniques like multi-hop RAG may rerank at each hop.
