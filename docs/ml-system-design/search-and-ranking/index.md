---
title: "Search & Ranking Systems"
tags:
  - ml-system-design
  - search-ranking
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# Search & Ranking Systems

The second most common ML system design domain — from semantic search to learning-to-rank and query understanding.

## Why Search Is the Second Most Common Interview Topic

Search and ranking is the most common ML system design topic after recommendation systems. Every major tech company has a search product:

| Company | Search Product | Scale |
|---------|---------------|-------|
| Google | Web Search | 8.5B queries/day |
| Amazon | Product Search | 3B+ queries/day |
| LinkedIn | People/Job Search | 1B+ queries/day |
| Airbnb | Listing Search | 100M+ queries/day |
| Spotify | Music/Podcast Search | 500M+ queries/day |
| Uber | Ride/Food Search | 100M+ queries/day |

**Why interviewers love it**:
- Covers the full ML system stack (data → model → serving → evaluation)
- Tests understanding of information retrieval fundamentals
- Requires latency-aware design (sub-100ms retrieval + ranking)
- Balances classical techniques (BM25) with modern ML (transformers)
- Rich evaluation framework (offline metrics, online metrics, human evaluation)

## The Search Pipeline

Every search system follows the same high-level pipeline. Understanding this pipeline is the key to answering any search interview question.

```mermaid
graph LR
    A[User Query] --> B[Query Understanding]
    B --> C[Query Rewriting]
    B --> D[Intent Classification]
    B --> E["NER & Tagging"]

    C --> F[Retrieval]
    D --> F
    E --> F

    F --> G[BM25 / Inverted Index]
    F --> H[Dense Retrieval / ANN]
    F --> I[Structured Filters]

    G --> J[Candidate Fusion]
    H --> J
    I --> J

    J --> K[Ranking]
    K --> L[Feature Assembly]
    L --> M[LambdaMART / Neural Ranker]
    M --> N[Re-Ranking]
    N --> O[Post-Processing]
    O --> P[Search Results]

    Q[Document Ingestion] --> R[Document Processing]
    R --> S[BM25 Index]
    R --> T[Embedding Model]
    T --> U[Vector Index]
    S --> G
    U --> H

    V[Click Logs] --> W[Training Pipeline]
    W --> M

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Pipeline Stages

| Stage | Purpose | Latency Budget | Key Techniques |
|-------|---------|---------------|---------------|
| **Query Understanding** | Transform raw query into structured representation | 10-20ms | Spell correction, intent classification, NER, expansion |
| **Retrieval** | From billions of documents, find ~1,000 candidates | 20-50ms | BM25, dense retrieval (bi-encoder + ANN), hybrid |
| **Ranking** | Score and order candidates by relevance | 10-30ms | LambdaMART, cross-encoder reranking, feature engineering |
| **Re-Ranking** | Apply business rules, diversity, freshness | 5-10ms | MMR, freshness boost, deduplication |
| **Post-Processing** | Snippets, highlighting, safe search | 5-10ms | Template rendering, content filtering |

## Search Topics

### Core Topics

| Topic | Description | Key Concepts |
|-------|-------------|-------------|
| [Semantic Search](./semantic-search.md) | Dense retrieval with bi-encoders and ANN indexing | Bi-encoders, contrastive learning, HNSW, FAISS, query-document asymmetry |
| [Learning to Rank](./learning-to-rank.md) | Ranking models from LambdaMART to neural re-rankers | Pointwise/pairwise/listwise, LambdaMART, cross-encoders, position bias |
| [Query Understanding](./query-understanding.md) | Transforming raw queries into structured representations | Intent classification, spell correction, NER, query expansion |
| [Hybrid Search](./hybrid-search.md) | Combining BM25 and dense retrieval | RRF, SPLADE, ColBERT, when keyword vs. semantic wins |
| [Search Relevance Evaluation](./search-relevance-evaluation.md) | Measuring and monitoring search quality | NDCG, MRR, interleaving, LLM-as-judge, online metrics |
| [Autocomplete & Suggestions](./autocomplete-and-suggestions.md) | Real-time query suggestions as users type | Trie/FST, prefix matching, ML ranking, debouncing |

## Recommended Study Order

For interview preparation, study these topics in order:

1. **[Query Understanding](./query-understanding.md)** — Start here. It's the entry point of every search pipeline and covers the fundamentals of how queries are processed.

2. **[Learning to Rank](./learning-to-rank.md)** — The most commonly asked topic. LambdaMART, feature engineering, and position bias are favorite deep-dive areas.

3. **[Semantic Search](./semantic-search.md)** — Dense retrieval is increasingly important. Know bi-encoders, contrastive learning, and ANN algorithms.

4. **[Hybrid Search](./hybrid-search.md)** — Builds on both BM25 and dense retrieval. RRF and the "when each approach wins" discussion are key.

5. **[Search Relevance Evaluation](./search-relevance-evaluation.md)** — Know NDCG@10 cold. Understand interleaving and online metrics.

6. **[Autocomplete & Suggestions](./autocomplete-and-suggestions.md)** — A focused sub-topic. Great for showing depth on latency optimization and data structures.

## Related Case Studies

| Case Study | Relevance |
|-----------|-----------|
| [Search Ranking](../case-studies/search-ranking.md) | Full end-to-end search system design — the canonical case study |
| Recommendation Systems | Shares ranking techniques (LTR, neural ranking) with search |

## Quick Reference: Search Metrics

| Metric | Formula | Use |
|--------|---------|-----|
| NDCG@K | DCG@K / IDCG@K | Primary offline metric (graded relevance) |
| MRR | avg(1/rank of first relevant) | Navigational search |
| MAP | avg(Precision@each relevant doc) | Binary relevance |
| Precision@K | relevant in top-K / K | User-facing quality |
| Recall@K | relevant in top-K / total relevant | Retrieval completeness |
| CTR | clicks / impressions | Online engagement |
| Reformulation rate | re-searches / total searches | Online satisfaction |
| Pogo-sticking rate | quick-back-and-click / sessions | Result quality signal |

## Quick Reference: Key Technologies

| Technology | Purpose | When to Use |
|-----------|---------|------------|
| Elasticsearch / Lucene | BM25 retrieval, inverted index | Lexical search, structured filters |
| FAISS / ScaNN | ANN search for dense vectors | Semantic retrieval |
| LightGBM / XGBoost | LambdaMART training | Primary ranking model |
| Sentence Transformers | Bi-encoder for dense retrieval | Query/document encoding |
| Cross-encoders | Reranking top-K candidates | High-precision reranking |
| ColBERT / SPLADE | Hybrid sparse-dense models | When you need both exact and semantic |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the two main components of a modern search system?", "options": ["Frontend and backend", "Retrieval (finding relevant candidates) and Ranking (ordering them by relevance)", "Indexing and querying", "Crawling and serving"], "correct": 1, "explanation": "Modern search systems have two main components: (1) Retrieval - finding relevant candidates from billions of documents using techniques like inverted indices, semantic search, and query expansion, and (2) Ranking - ordering the retrieved candidates by relevance using ML models that consider hundreds of features. This two-stage architecture balances recall (not missing relevant documents) with precision (correctly ordering what was found)."}, {"question": "Why is search typically the second most common ML system design interview topic after recommendations?", "options": ["It is easier than recommendations", "Every major tech company has search infrastructure, it combines information retrieval with ML ranking, and tests both systems and ML depth", "It requires less code", "It has simpler metrics"], "correct": 1, "explanation": "Search is the second most common topic because: (1) every major tech company has search (Google, Amazon product search, Uber destination search, Airbnb listing search, LinkedIn job/people search), (2) it combines classical information retrieval (inverted indices, BM25) with modern ML ranking (deep learning, learning-to-rank), and (3) it tests both systems depth (indexing, sharding, caching) and ML depth (ranking models, evaluation metrics like NDCG). The breadth makes it an excellent interview signal."}]'></div>

<div class="flashcard-deck" data-deck-id="index" data-cards='[{"front": "What are the two main components of a modern search system?", "back": "Retrieval (finding relevant candidates from billions of documents) and Ranking (ordering them by relevance). This two-stage architecture balances recall with precision."}, {"front": "Why is search the second most common ML system design interview topic?", "back": "Every major tech company has search infrastructure. It combines classical IR (inverted indices, BM25) with modern ML ranking, testing both systems depth and ML depth."}, {"front": "What is NDCG and how is it computed?", "back": "Normalized Discounted Cumulative Gain is the primary offline metric for search. NDCG@K = DCG@K / IDCG@K, where DCG rewards relevant documents appearing higher in ranked results."}, {"front": "What are the main stages of the search pipeline?", "back": "Query understanding (10-20ms), retrieval (20-50ms), ranking (10-30ms), re-ranking (5-10ms), and post-processing (5-10ms). Total latency budget is typically under 100ms."}, {"front": "What is the difference between bi-encoders and cross-encoders in search?", "back": "Bi-encoders independently encode query and document for fast ANN retrieval. Cross-encoders jointly encode query and document for high-precision reranking but are too slow for full retrieval."}, {"front": "What is LambdaMART and why is it popular for ranking?", "back": "LambdaMART is a gradient boosted tree model using pairwise loss with Lambda gradients. It handles hundreds of features, is robust to overfitting, and remains competitive with neural rankers."}, {"front": "When should hybrid search combine BM25 with dense retrieval?", "back": "When exact keyword matching matters alongside semantic understanding. RRF combines scores. BM25 wins for rare terms and exact matches; dense retrieval wins for semantic intent and paraphrases."}]'></div>
