---
title: Reranking
tags:
  - genai
  - rag
  - reranking
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Reranking

## TL;DR

Reranking is the single highest-ROI improvement to a naive RAG pipeline. The standard pattern — retrieve top-20 with a fast bi-encoder, rerank to top-5 with a cross-encoder — adds ~100ms of latency for a 5-15% precision gain. A cross-encoder jointly encodes query and candidate, producing a relevance score far more accurate than bi-encoder similarity.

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

???+ eli5 "🧸 Explain Like I'm 5"
    ColBERT scores a (query, document) pair with "late interaction": encode every query token into
    a vector q_i and every document token into d_j separately (no cross-attention yet). Then for
    each query token, find the document token it matches best (max dot product over all d_j). Sum
    those per-token max scores across all query tokens. This means each query token gets credit for
    its single best match in the document, and the total score reflects how thoroughly the document
    covers all query concepts. Document token vectors can be pre-computed and stored, so only the
    query tokens need to be computed at query time — much faster than a full cross-encoder.

This is faster than a cross-encoder (document tokens can be pre-computed) but slower than a bi-encoder (still requires per-query interaction). It's a middle ground that's increasingly popular.

### Lost-in-the-Middle Problem

LLMs tend to pay more attention to information at the beginning and end of the context, and less to the middle. Reranking helps mitigate this by ensuring the most relevant documents are at the top (beginning) of the context window.

## Key Equations

**Cross-encoder relevance score**:

$$\text{score}(q, d) = \sigma(\mathbf{W} \cdot \text{Transformer}(\text{[CLS] } q \text{ [SEP] } d \text{ [SEP]}) + b)$$


where $\sigma$ is sigmoid and $\mathbf{W}$ is a learned projection head.

**ColBERT MaxSim** (late interaction):

$$\text{score}(Q, D) = \sum_{i=1}^{|Q|} \max_{j=1}^{|D|} \mathbf{q}_i \cdot \mathbf{d}_j$$


???+ eli5 "🧸 Explain Like I'm 5"
    Reranking re-orders the first candidates so the best truly rise to the top. Picture hiring: a quick resume scan (bi-encoder) narrows to the top 20, then a face-to-face interview (cross-encoder) compares each one against the job in detail. The interview catches nuance the quick scan missed, so the final ranking is much better. ColBERT is a faster middle ground: it gives each word of the question its own best-matching word in the document and adds those individual match scores up. It is not as thorough as the full interview, but far faster and still far more accurate than the first scan.

**Reranking effectiveness** — measured by comparing Recall@k before and after reranking:

$$\Delta\text{Recall@}k = \text{Recall@}k_{\text{after}} - \text{Recall@}k_{\text{before}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


Typical improvement: +5-15% Recall@5 when reranking top-20 → top-5.

**Latency cost** of reranking $n$ candidates with a cross-encoder:

$$T_{\text{rerank}} = n \cdot T_{\text{single pair}}$$

???+ eli5 "🧸 Explain Like I'm 5"
    For Key Equations, the formula turns raw scores into usable weights. Higher scores get more influence, and the weighted result carries the most relevant information into the next step.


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

## Walkthrough

???+ example "Step 1: Bi-Encoder vs. Cross-Encoder — The Core Distinction"
    The bi-encoder encodes query and document independently into separate vectors, then compares them with cosine similarity or dot product. It's fast (document vectors pre-computed) but loses the interaction between query and document tokens — it never sees them together. The cross-encoder concatenates query and document into a single input: `[CLS] query [SEP] document [SEP]` and processes them jointly with full cross-attention, producing a single relevance score. This is far more accurate but requires one forward pass per (query, document) pair, making it too slow for corpus-wide search. The bi-encoder is for candidate retrieval; the cross-encoder is for reranking a small candidate set.

??? example "Step 2: The Two-Stage Retrieval Pattern"
    The standard production pattern: retrieve top-20 to top-50 candidates with a fast bi-encoder (or hybrid BM25 + dense), then rerank with a cross-encoder to top-3 to top-5. The bi-encoder stage is recall-oriented (cast a wide net), the cross-encoder stage is precision-oriented (select the best). This two-stage pattern balances speed and accuracy: the bi-encoder searches millions of documents in milliseconds, the cross-encoder evaluates only 20–50 pairs in ~100ms. The reranked order determines which documents appear at the top of the LLM's context window, directly influencing generation quality.

??? example "Step 3: Cross-Encoder Reranking in Practice"
    Use a cross-encoder model like `cross-encoder/ms-marco-MiniLM-L-6-v2` (fast, open-source, ~5ms/pair) or `bge-reranker-v2-m3` (multilingual, stronger). Score all (query, candidate) pairs, sort by score, and keep the top results. Batch inference processes all candidates in a single forward pass for efficiency. The reranker's score also serves as a retrieval quality signal — a low top score suggests the initial retrieval may have missed relevant documents. For production, deploy the reranker as a stateless microservice on GPU. Self-hosted cost: ~$0.001 per query; API reranker (Cohere): ~$0.002 per query.

??? example "Step 4: ColBERT and Late Interaction — A Middle Ground"
    ColBERT's late interaction computes similarity as the sum of max-similarity scores per query token: each query token finds its best-matching document token, and those individual match scores sum up. This is more nuanced than bi-encoder cosine similarity (which treats the whole vector as a single blob) but faster than full cross-attention (document token embeddings can be pre-computed). Performance: ~2ms/pair vs. ~5ms for a cross-encoder. ColBERT is increasingly popular as a faster reranker for latency-sensitive applications where even 100ms of cross-encoder time is too expensive.

??? example "Step 5: Production Reranking — When and How"
    Add reranking when retrieval precision is the bottleneck — typically when Recall@5 < 90% with the bi-encoder alone. The ~100ms latency cost is usually acceptable because LLM generation (1–3s) dominates end-to-end latency. Skip reranking when: latency budget is extremely tight (<500ms total), the candidate set is already small (<5 documents), or the bi-encoder already achieves >95% Recall@5. Reranking also helps mitigate the "lost-in-the-middle" problem by ensuring the most relevant documents are at the top of the context. Always measure the lift: compare Recall@5 before and after reranking on a held-out test set.

## Connections

- **→ [RAG Fundamentals](rag-fundamentals.md)**: Reranking is a post-retrieval enhancement to the RAG pipeline.
- **→ [Retrieval Strategies](retrieval-strategies.md)**: Hybrid retrieval feeds candidates to the reranker. Better initial retrieval = better reranking candidates.
- **→ [Embedding Models](embedding-models.md)**: Bi-encoders (embeddings) do initial retrieval; cross-encoders do reranking. Different architectures for different stages.
- **→ [Vector Databases](vector-databases.md)**: The vector DB returns top-$k$ candidates; the reranker refines them.
- **→ [Advanced RAG](advanced-rag.md)**: Advanced techniques like multi-hop RAG may rerank at each hop.
- **→ [Corrective RAG](corrective-rag.md)**: Reranker scores serve as a lightweight retrieval quality proxy for corrective RAG's verification layer.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key architectural difference between a bi-encoder and a cross-encoder?", "options": ["Bi-encoders use transformers while cross-encoders use RNNs", "Bi-encoders encode query and document independently; cross-encoders encode them jointly with cross-attention", "Bi-encoders are always faster but less accurate than cross-encoders in all scenarios", "Cross-encoders can pre-compute document embeddings while bi-encoders cannot"], "correct": 1, "explanation": "The fundamental difference is that bi-encoders encode query and document independently into separate vectors compared via cosine similarity, while cross-encoders concatenate query and document into a single input and process them jointly with full cross-attention, producing a more accurate relevance score."}, {"question": "What is the standard two-stage retrieval pattern that includes reranking?", "options": ["Retrieve top-5 with cross-encoder, rerank with bi-encoder to top-20", "Retrieve top-20 with fast bi-encoder, rerank to top-5 with cross-encoder, then send to LLM", "Retrieve all documents with BM25, filter with regex, then send to LLM", "Retrieve top-100 with bi-encoder, send all to LLM for ranking"], "correct": 1, "explanation": "The standard pattern is a fast first pass with a bi-encoder to retrieve top-20 to 50 candidates, then a slower but more accurate cross-encoder reranks those candidates down to top-3 to 5 for the LLM context window. This balances speed and retrieval quality."}, {"question": "How does ColBERT late interaction differ from a traditional cross-encoder?", "options": ["ColBERT uses no neural network at all", "ColBERT encodes query and document tokens independently then computes similarity as a sum of max-similarity scores per query token, which is faster than full cross-attention", "ColBERT only works with single-word queries", "ColBERT requires more compute than a cross-encoder for the same number of candidates"], "correct": 1, "explanation": "ColBERT uses late interaction: it independently encodes query and document tokens into contextualized embeddings, then computes MaxSim which sums the maximum cosine similarity for each query token across all document tokens. This is faster than cross-encoders because document token embeddings can be pre-computed."}, {"question": "What is the lost-in-the-middle problem and how does reranking help mitigate it?", "options": ["Documents in the middle of a corpus are never retrieved; reranking fixes the index", "LLMs pay more attention to the beginning and end of the context window; reranking ensures the most relevant documents are placed at the top", "Long documents lose information in their middle sections; reranking splits them into smaller chunks", "The middle layer of the transformer loses information; reranking adds an extra layer"], "correct": 1, "explanation": "LLMs tend to pay more attention to information at the beginning and end of their context window, with less attention to the middle. Reranking ensures the most relevant documents are placed at the top of the context, maximizing the chance the LLM uses the most important information."}, {"question": "When should you skip reranking in a RAG pipeline?", "options": ["When you have more than 50 documents to rerank", "When latency is extremely sensitive, retrieval quality is already very high above 95 percent Recall@5, or the candidate set is fewer than 5 documents", "Reranking should never be skipped as it always improves results", "When using a vector database that supports built-in reranking"], "correct": 1, "explanation": "Reranking can be skipped when the latency budget is extremely tight, when initial retrieval already achieves very high quality, or when the candidate set is so small that reranking provides negligible improvement. The key is to measure the reranking lift on your specific data before deciding."}]'></div>
<div class="flashcard-deck" data-deck-id="reranking" data-cards='[{"front": "What is reranking and why is it needed in RAG?", "back": "Reranking applies a more expensive but more accurate model to re-score the top-k results from a cheap first-stage retriever. It improves precision at the top of the ranked list, ensuring the most relevant results are used for generation."}, {"front": "How does cross-encoder reranking differ from bi-encoder retrieval?", "back": "Bi-encoders compute separate embeddings for query and document independently (fast, can pre-compute). Cross-encoders process query and document together in one forward pass (slow, O(N) per query) but capture fine-grained relevance interactions."}, {"front": "What is ColBERT-style late interaction for reranking?", "back": "Each query token embedding interacts with each document token embedding via cosine similarity, aggregated into a single relevance score. More expressive than bi-encoder but with pre-computed document embeddings for efficiency."}, {"front": "What is the computational cost trade-off in reranking?", "back": "Reranking k documents costs O(k) cross-encoder passes. Typical k values are 10-100. For latency-critical applications, use smaller k (10-20). For maximum accuracy, use larger k (50-100). Reranking adds 10-200ms per query."}, {"front": "When should you skip reranking in a RAG pipeline?", "back": "When latency is critical and the first-stage retriever already has high precision. When the embedding model is strong enough that reranking provides minimal lift. When compute budget cannot accommodate the additional inference cost."}, {"front": "What is LLM-based reranking?", "back": "Using an LLM to score relevance by prompting it with the query and document. More flexible than trained rerankers but significantly slower and more expensive. Best for complex relevance judgments that require reasoning."}]'></div>


