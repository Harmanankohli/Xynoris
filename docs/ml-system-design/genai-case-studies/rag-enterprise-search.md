---
title: "Design an Enterprise RAG Search System"
tags:
  - genai
  - rag
  - retrieval
  - enterprise-search
  - embeddings
  - llm
last_reviewed: 2026-07
---

# Design an Enterprise RAG Search System

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [RAG Fundamentals](../../genai/rag/rag-fundamentals.md)
    - [Embedding Models](../../genai/rag/embedding-models.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Enterprise RAG search lets an employee ask "what's our policy on remote work?" and get a cited answer from the company's internal Confluence, Slack threads, and HR docs — instead of hunting through 10M documents manually. The system converts all documents into embedding vectors, stores them in a vector database, and at query time finds the most relevant passages to hand to an LLM for a final answer. The hard parts are respecting who can see which documents, keeping the index up to date, and not making up an answer when the documents don't contain one.

## Problem Statement

> **Interviewer prompt:** Design an enterprise knowledge base search system that lets employees ask natural language questions and get accurate, cited answers from internal documentation — Confluence, Google Drive, Slack threads, and code repositories. The system must enforce per-document access control, handle 10M+ documents, serve 1,000+ concurrent users, and return results in under 3 seconds.

## Clarifying Questions to Ask

- **Sources**: How many distinct content sources? Are they API-accessible or require crawling? What's the update frequency per source?
- **Access control**: Is permissioning per-document, per-folder, or role-based? Can a single user have access to a subset of Confluence spaces?
- **Freshness**: How stale can results be? Minutes, hours, or is next-day acceptable for newly created documents?
- **Languages**: Is the corpus multilingual? Must the system handle queries in languages other than English?
- **Hallucination tolerance**: Is it acceptable to return "I don't know" rather than a potentially incorrect answer? What's the cost of a wrong citation?

## High-Level Architecture

```mermaid
graph TD
    A[User Query] --> B[API Gateway]
    B --> C[Query Understanding<br/>Rewrite + Expand]
    C --> D[Hybrid Search]
    D --> E[Dense Retrieval<br/>Vector DB]
    D --> F[Sparse Retrieval<br/>Elasticsearch]
    E --> G[Access Control<br/>Filter]
    F --> G
    G --> H[Reciprocal Rank<br/>Fusion]
    H --> I[Reranker<br/>Cross-Encoder]
    I --> J[LLM Generator<br/>with Citations]
    J --> K[Response + Sources]

    L[Confluence] --> M[Ingestion Pipeline]
    N[Google Drive] --> M
    O[Slack Threads] --> M
    P[Code Repos] --> M
    M --> Q[Chunker]
    Q --> R[Embedder]
    R --> E
    Q --> S[BM25 Index]
    S --> F
    M --> T[ACL Sync]
    T --> G

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **Retrieval-Augmented Generation (RAG)** pipeline with four core ML components:

1. **Dense retrieval**: Embed queries and document chunks into a shared vector space; find semantically similar passages via approximate nearest neighbor (ANN) search.
2. **Sparse retrieval**: Traditional keyword-based search (BM25) to catch exact matches — product names, error codes, Jira ticket IDs.
3. **Reranking**: A cross-encoder model scores (query, passage) pairs to rerank the fused candidate set for precision.
4. **Generation**: An LLM synthesizes a natural-language answer from the top passages, with inline citations pointing to source documents.

### Objective Function

- **Embedding model**: Contrastive loss (InfoNCE) on (query, positive passage, negative passages) triples.
- **Reranker**: Binary cross-entropy on (query, passage, relevance_label) pairs.
- **Generator**: Standard autoregressive loss; optionally fine-tuned with domain-specific QA pairs.

### Evaluation Metrics

| Component | Offline Metric | Online Metric |
|-----------|---------------|---------------|
| Retrieval | Recall@10, Recall@20, MRR, NDCG@10 | Click-through on cited sources |
| Reranking | NDCG@5, MRR after rerank | Answer usefulness rating (thumbs up/down) |
| Generation | Faithfulness (FActScore), ROUGE-L | Human-rated accuracy, hallucination rate |
| End-to-end | Answer correctness on gold QA set | User satisfaction, time-to-answer |

## Step 2: Data

### Data Sources & Ingestion

| Source | Volume | Update Frequency | Access Model |
|--------|--------|-----------------|--------------|
| Confluence | 2M+ pages | Real-time webhooks | Space-level permissions |
| Google Drive | 5M+ files | Polling every 15 min | File/folder ACLs |
| Slack | 3M+ threads | Near-real-time via Events API | Channel-level membership |
| Code repos (GitHub) | 100K+ repos | Push hooks | Repo-level permissions |

### Chunking Strategy

- **Documents**: Split into 300–500 token chunks with 50-token overlap. Preserve heading hierarchy as metadata (`h1 > h2 > h3` breadcrumb).
- **Slack threads**: Treat each thread as a single chunk. Include channel name and participant list as metadata.
- **Code files**: Chunk by function/class. Include file path, language, and repo name as metadata. Maintain parent-child links for context expansion.
- **Tables**: Serialize rows as key-value pairs. Keep column headers in each row chunk.

### Metadata Schema

```json
{
  "doc_id": "confluence:page:12345",
  "source": "confluence",
  "title": "Q3 OKRs — Platform Team",
  "breadcrumb": ["Engineering", "Platform", "OKRs"],
  "last_modified": "2025-09-15T10:30:00Z",
  "acl_groups": ["eng-platform", "eng-leadership"],
  "chunk_index": 3,
  "total_chunks": 12
}
```

## Step 3: Model

### Embedding Model

- **Model**: E5-Large-v2 (335M params, 1024-d embeddings) or BGE-Large for multilingual support.
- **Fine-tuning**: Domain-adaptive pretraining on 1M internal document pairs, then contrastive fine-tuning on 50K (query, relevant passage) pairs collected from search click logs.
- **Dimensionality**: 1024-d. Optionally reduce to 256-d via Matryoshka representation learning for storage savings with <2% recall loss.

### Sparse Retrieval (BM25)

- **Engine**: Elasticsearch with custom analyzers per source type (code tokenizer for repos, standard for docs).
- **Fields**: Content text, title, breadcrumb path, metadata tags. Weight title 2x over body.

### Reranker

- **Model**: MiniLM-L6-v2 cross-encoder (22M params) or BGE-reranker-v2-m3 for multilingual.
- **Input**: Concatenated `[query] [SEP] [passage]` pairs. Score top-20 candidates from fusion.
- **Latency**: ~5ms per pair on GPU; ~50ms total for 20 candidates.

### Generator (LLM)

- **Model**: GPT-4o (API) or self-hosted Llama-3-70B with 4-bit AWQ quantization.
- **Prompt template**:

```text
You are an enterprise search assistant. Answer the user's question using ONLY the provided sources.
Cite each claim with [1], [2], etc. If the sources don't contain the answer, say "I don't have enough information."

Sources:
[1] {title} — {breadcrumb} (last updated: {date})
{chunk_text}

[2] ...

Question: {user_query}
Answer:
```

- **Fine-tuning**: LoRA on 10K internal (question, context, cited-answer) triples to improve citation accuracy.

## Step 4: Serving & Inference

### Request Flow

```text
User query arrives (1,000 concurrent users, ~10 req/s avg, ~100 req/s peak)
  → Query rewrite (expand acronyms, correct typos): ~50ms
  → Dense retrieval (Qdrant ANN, top-20): ~15ms
  → Sparse retrieval (Elasticsearch, top-20): ~15ms
  → ACL filter (intersection with user permissions): ~5ms
  → Reciprocal Rank Fusion: ~2ms
  → Cross-encoder rerank (top-5): ~25ms
  → LLM generation (500 tokens max): ~1.5s (streaming TTFT ~400ms)
  → Total: <2s TTFT, <3s full response
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Documents | 10M+ |
| Chunks (after dedup) | ~50M |
| Embedding index size | 50M × 1024-d × 2B = ~100GB |
| Concurrent users | 1,000+ |
| Peak QPS | 100 |
| End-to-end latency (p95) | <3 sec |
| Embedding model | 335M params (~1.3GB) |
| Reranker | 22M params (~90MB) |
| LLM (Llama-3-70B, 4-bit) | ~35GB |

### Infrastructure

- **Vector DB**: Qdrant cluster (6 nodes, sharded by source). HNSW index with `ef_construction=256`, `m=32`.
- **Elasticsearch**: 5-node cluster for BM25, with per-source indices.
- **LLM serving**: vLLM on 4× A100 GPUs with continuous batching and 4-bit AWQ quantization.
- **ACL cache**: Redis caching user → group mappings with 5-min TTL. Precompute group → document bitmaps for fast filtering.

!!! warning "Access Control at Scale"
    Filtering 50M chunks by per-user ACLs at query time is expensive. Precompute a document-level permission bitmap per group. At query time, OR the bitmaps of the user's groups, then AND with retrieval results. Store bitmaps in Redis for sub-millisecond lookups.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Golden QA set**: 2,000 internal questions with human-written reference answers and source citations.
- **Retrieval**: Recall@10 target >90%, Recall@20 target >95%.
- **Faithfulness**: FActScore >85% — every cited claim must be supported by the source text.
- **Citation accuracy**: >90% of cited sources should actually support the claim.

### Human Evaluation

- Weekly review of 200 random queries. Score accuracy, completeness, citation quality, and hallucination.
- Track "unhelpful" rate — percentage of queries where users immediately rephrase or abandon.

### Continuous Improvement

- **Click feedback**: Track which cited sources users click. Use as weak supervision for retrieval fine-tuning.
- **Query log mining**: Cluster failed queries (no clicks, immediate rephrases) to identify knowledge gaps.
- **Embedding refresh**: Retrain embedding model quarterly on new (query, passage) pairs from click logs.

## Step 6: Edge Cases & Scale

### Conversational Search

- Maintain conversation history (last 5 turns) for follow-up questions ("What about Q4?").
- Rewrite follow-up queries into standalone questions using the LLM before retrieval.
- Track topic shifts — if the user changes topic, drop stale context.

### Document Freshness

- Index updates propagate within 15 minutes for webhooks, 1 hour for polled sources.
- Stale document detection: flag chunks not re-crawled in 90+ days. Deprioritize in ranking.
- Version-aware retrieval: show the latest version but allow users to request historical versions.

### Multilingual Support

- Use multilingual embeddings (BGE-M3 or E5-multilingual) for cross-lingual retrieval.
- Detect query language and prefer results in the same language, but allow cross-lingual matches.

### Deduplication

- Near-duplicate detection via MinHash on chunk text. Merge duplicates but retain all source metadata for ACL filtering.
- Cross-source dedup: a Confluence page and a Slack message quoting it should not both appear.

## Common Mistakes

1. **No access control in retrieval**: Returning results the user isn't authorized to see is a security breach. Filter by ACLs *before* returning results, not in post-processing.
2. **Ignoring sparse retrieval**: Dense embeddings miss exact keyword matches (error codes, ticket IDs, acronyms). Always combine dense + sparse.
3. **Chunking too large**: Chunks >512 tokens dilute embedding quality and waste context window. Keep chunks focused.
4. **No citation grounding**: The LLM will hallucinate sources if not explicitly instructed to cite. Use structured prompts and validate citations post-generation.
5. **Treating all sources equally**: Slack messages are lower quality than official docs. Weight source authority in ranking.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | 10M+ docs, 1000 users, <3s latency, ACL enforcement, multi-source |
| 3–7 min | Ingestion Pipeline | Crawl → chunk → embed → index. Per-source adapters, ACL sync |
| 7–12 min | Retrieval Design | Hybrid dense+sparse, RRF fusion, metadata filtering, ACL bitmap |
| 12–16 min | Reranking & Generation | Cross-encoder rerank, LLM with citations, prompt engineering |
| 16–20 min | Access Control | Group-based ACLs, bitmap precomputation, Redis caching |
| 20–24 min | Scale & Latency | Qdrant sharding, vLLM batching, streaming responses |
| 24–27 min | Conversational Search | Query rewrite, topic tracking, follow-up handling |
| 27–30 min | Evaluation & Iteration | Golden QA set, faithfulness scoring, click feedback loop |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the RAG system combine dense retrieval (embeddings) with sparse retrieval (BM25) instead of using dense retrieval alone?", "options": ["Dense retrieval is too expensive to run at scale without BM25 as a filter", "BM25 catches exact keyword matches like error codes, ticket IDs, and acronyms that embeddings semantically compress away", "Sparse retrieval is required for access control filtering", "Dense retrieval cannot index more than 1M documents"], "correct": 1, "explanation": "Dense embeddings map semantically similar text to nearby vectors, but this compression loses exact lexical matching. Queries containing error codes (e.g., HTTP 503), ticket IDs (e.g., JIRA-1234), or specific acronyms may not retrieve the correct documents via similarity search alone. BM25 provides exact keyword matching that complements the semantic understanding of dense retrieval, and reciprocal rank fusion merges both result sets effectively."}, {"question": "What is the purpose of precomputing group-to-document permission bitmaps for ACL filtering, and why is this necessary at 50M chunks?", "options": ["To reduce the storage cost of ACL metadata in the vector database", "To enable sub-millisecond permission checks at query time by OR-ing group bitmaps instead of filtering 50M chunks individually", "To allow users to share specific documents with external collaborators", "To compress the embedding index for faster ANN search"], "correct": 1, "explanation": "Filtering 50M chunks by per-user ACLs at query time would be prohibitively slow if done naively. By precomputing a bitmap per group (where each bit represents a document), the system can OR together the bitmaps of all groups a user belongs to, then AND with retrieval results. This reduces the permission check to bitwise operations on compact data structures cached in Redis, achieving sub-millisecond lookups regardless of corpus size."}, {"question": "Why is the cross-encoder reranker applied to only the top-20 candidates from fusion rather than all 50M chunks?", "options": ["Cross-encoders cannot process more than 20 inputs", "Cross-encoder inference is O(n) in compute per (query, passage) pair, making it too expensive to run on the full corpus but precise enough to reorder a small candidate set", "The reranker model has a maximum input length of 20 tokens", "Reranking more than 20 candidates causes the vector database to crash"], "correct": 1, "explanation": "A cross-encoder scores each (query, passage) pair jointly, which is computationally expensive — roughly 5ms per pair on GPU. Running this on all 50M chunks would take days. Instead, the cheaper bi-encoder retrieval (dense + sparse) narrows the candidate set to ~20 documents, and the cross-encoder reranks only those 20 for precision. This two-stage approach balances recall (broad retrieval) with precision (targeted reranking)."}, {"question": "What does FActScore measure in the context of RAG generation evaluation, and why is it preferred over ROUGE-L?", "options": ["FActScore measures latency; ROUGE-L measures accuracy", "FActScore verifies that each cited claim in the response is supported by the source text; ROUGE-L only measures surface-level token overlap", "FActScore evaluates retrieval recall; ROUGE-L evaluates generation fluency", "They are interchangeable metrics with different names"], "correct": 1, "explanation": "FActScore decomposes a generated response into individual claims and checks whether each claim is entailed by the source documents. This directly measures faithfulness — whether the model is grounding its answer in retrieved evidence. ROUGE-L only measures n-gram overlap between generated and reference text, which can be high even for hallucinated content that uses similar vocabulary. For RAG systems where grounding is critical, FActScore is a much stronger signal of generation quality."}, {"question": "Why should access control filtering happen before returning results rather than as a post-processing step?", "options": ["Post-processing is slower than pre-filtering", "Filtering before returning ensures users never see unauthorized results in intermediate responses or debug logs, which is a security breach", "Pre-filtering improves retrieval recall", "Post-processing cannot handle group-based permissions"], "correct": 1, "explanation": "If ACL filtering is done after retrieval results are assembled, there is a window where unauthorized document content exists in the response pipeline — potentially appearing in debug logs, error messages, or partial streaming responses. Filtering at the retrieval stage (before results leave the database) ensures unauthorized content never enters the application layer at all. This is a defense-in-depth approach that prevents information leakage even if downstream components misbehave."}]'></div>

<div class="flashcard-deck" data-deck-id="rag-enterprise-search" data-cards='[{"front": "Why does the RAG system combine dense retrieval with sparse retrieval?", "back": "Dense embeddings capture semantic similarity but lose exact lexical matching. BM25 catches exact keyword matches like error codes, ticket IDs, and acronyms that embeddings semantically compress away."}, {"front": "What is the purpose of precomputing group-to-document permission bitmaps for ACL filtering?", "back": "Filtering 50M chunks by per-user ACLs at query time would be prohibitively slow. Bitmaps enable sub-millisecond permission checks by OR-ing group bitmaps and AND-ing with retrieval results."}, {"front": "Why is the cross-encoder reranker placed after fusion of dense and sparse results?", "back": "The cross-encoder is computationally expensive but highly accurate. By applying it only to the top-20 fused candidates rather than the full corpus, it provides precise reranking at acceptable latency (~50ms total)."}, {"front": "What chunking strategy does the system use for different content types?", "back": "Documents are split into 300-500 token chunks with 50-token overlap preserving heading hierarchy. Slack threads are kept as single chunks. Code files are chunked by function/class."}, {"front": "How does the system handle conversational search with follow-up questions?", "back": "Conversation history (last 5 turns) is maintained. Follow-up queries are rewritten into standalone questions using the LLM before retrieval. Topic shifts drop stale context."}, {"front": "What is the continuous improvement loop for the enterprise search system?", "back": "Click feedback on cited sources provides weak supervision for retrieval fine-tuning. Failed queries are mined to identify knowledge gaps. Embedding models are retrained quarterly on new query-passage pairs."}]'></div>

