---
title: Design a Search Ranking System
tags:
  - ml-system-design
  - case-studies
  - search-ranking
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Search Ranking System

???+ eli5 "🧸 Explain Like I'm 5"
    Search ranking decides which 10 results to show on page 1 from a billion options — in under 300 milliseconds. The system first retrieves a few thousand candidates (fast keyword matching), then ranks them carefully using ML (relevance to query, user intent, business signals like popularity and revenue). Good ranking isn't just "most relevant first" — it balances relevance, freshness, diversity, and business goals simultaneously.

## Problem Statement

Design the search ranking system for a platform with 1B+ searchable documents (products, listings, or content). The system must handle 50K QPS with end-to-end latency under 300ms, returning highly relevant results while balancing relevance, freshness, and business objectives.

## Clarifying Questions to Ask

- **Retrieval vs. ranking**: Are we designing the full stack (retrieval + ranking) or just the ranking layer? What retrieval infrastructure already exists?
- **Query types**: What fraction of queries are navigational ("Nike Air Max 90"), informational ("best running shoes for flat feet"), or transactional ("buy laptop under $1000")? Each type needs different handling.
- **Semantic understanding**: Do we need to handle synonym expansion, spell correction, and query rewriting, or is that a separate system?
- **Freshness**: How important is indexing latency? Should newly published documents appear in search within minutes or hours?
- **Personalization**: Should results be personalized per user, or is this a purely relevance-based ranking?

## High-Level Architecture

```mermaid
graph LR
    A[User Query] --> B[Query Understanding]
    B --> C[Query Rewriting<br/>Spell Check, Synonyms]
    B --> D[Intent Classification]
    C --> E[Retrieval Layer]
    D --> E
    E --> F[BM25 / Inverted Index]
    E --> G[Dense Retrieval<br/>Bi-Encoder ANN]
    E --> H[Structured Filters<br/>Elasticsearch]
    F --> I[Top-K Candidate Fusion]
    G --> I
    H --> I
    I --> J[Feature Assembly]
    J --> K[Ranking Model<br/>Cross-Encoder]
    K --> L[Re-Ranking<br/>Freshness, Diversity]
    L --> M[Search Results]

    N[Document Ingestion] --> O[Document Parser]
    O --> P[Embedding Generator]
    P --> Q[Vector Index<br/>Faiss/ScaNN]
    Q --> G
    O --> R[Inverted Index<br/>Elasticsearch]
    R --> F

    S[Click Logs] --> T[Training Pipeline]
    T --> K

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

Search ranking is a **learning-to-rank** (LTR) problem. Given a query and a set of candidate documents, the model scores each (query, document) pair. The score determines the ranking order. This is a listwise optimization problem — we care about the ordering, not individual scores in isolation.

### Objective Function

- **LambdaMART / LambdaRank**: Directly optimizes NDCG. Uses gradient-based approach where the gradient is weighted by the change in NDCG from swapping pairs. This is the industry standard for LTR.
- **Neural cross-encoder alternative**: Optimize cross-entropy on relevance labels (0-4 scale: irrelevant → perfectly relevant) with a listwise loss wrapper.

### Evaluation Metrics

| Offline | Online |
|---------|--------|
| NDCG@10, NDCG@20 | Click-through rate on search results |
| MRR (Mean Reciprocal Rank) | Query reformulation rate (lower = better) |
| Precision@K for each relevance grade | Zero-result rate (lower = better) |
| ERR (Expected Reciprocal Rank) | Time-to-click, session success rate |

## Step 2: Data

### Data Sources

- **Query logs**: 10B+ queries/month with clicked/selected documents, dwell time on result pages, reformulations, and purchase/conversion events.
- **Relevance judgments**: Human-rated query-document pairs on a 0-4 scale (bad, fair, good, excellent, perfect). ~1M rated pairs available; budget for 10K new ratings per week.
- **Document features**: Freshness (age of last update), quality score (user ratings, return rate), popularity (7-day impressions), textual relevance (BM25 score), structured attributes (price, category, brand).
- **Query features**: Query frequency, query length, detected intent category, query embedding.

### Feature Engineering

- **Query-document matching features**: BM25 score, TF-IDF cosine similarity, query term coverage in title/description, field-level match scores (title match > description match).
- **Document quality features**: Average rating, number of reviews, seller/listing quality score, historical CTR when shown for similar queries.
- **Personalization features (if applicable)**: User's past category preferences, brand affinity, price range preference, recently viewed items.
- **Freshness features**: Document age, time since last update, freshness decay score.
- **Engagement features**: Historical CTR at this position, expected CTR (position-debiased), conversion rate.

### Labeling Strategy

- **Implicit labels**: Click/no-click with position debiasing (inverse propensity weighting). Use last-click or skip-above/skip-next formulation from click models.
- **Explicit labels**: Crowdsourced relevance ratings on a 0-4 scale. Use for evaluation and periodic model calibration.
- **Hybrid**: Train on implicit labels (10B+ examples) and fine-tune/evaluate on explicit labels (1M examples).

## Step 3: Model

### Stage 1: Retrieval (Candidate Generation)

Goal: From 1B+ documents, retrieve the top 1,000 candidates in <50ms.

1. **Lexical retrieval (BM25)**: Elasticsearch inverted index. Standard BM25 with field boosting (title 3x, description 1x). Returns top-500 candidates. ~10ms.
2. **Dense retrieval**: Bi-encoder model (e.g., E5-Large or BGE-Large, 335M parameters). Document embeddings precomputed and stored in a ScaNN index (512 shards). Query embedding computed at serving time (~5ms). Returns top-500 candidates. ~15ms.
3. **Fusion**: Reciprocal Rank Fusion (RRF) to merge lexical and dense results. Deduplicate, return top-1,000.

### Stage 2: Ranking (Scoring)

- **Model**: LambdaMART with 500+ features as the primary ranker. This is an ensemble of gradient-boosted decision trees (XGBoost/LightGBM), ~2,000 trees, depth 8.
  - **Why LambdaMART over neural**: Faster inference (~1ms for 1,000 candidates vs. 50ms+ for cross-encoder), handles tabular features natively, interpretable feature importances, robust with less training data.
  - **When to switch to neural**: When you have >10M labeled pairs and need to capture semantic relevance beyond keyword matching. A cross-encoder (MiniLM, 335M params) can be used as a secondary reranker on the top-50 from LambdaMART.
- **Cross-encoder reranker (optional)**: For the top-50 candidates from LambdaMART, run a cross-encoder that jointly encodes (query, document_title + snippet) and produces a relevance score. Adds ~20ms but captures semantic similarity that BM25 and features miss.

### Training Pipeline

- **Data**: Last 90 days of click logs, position-debiased. ~10B training examples.
- **Training**: LightGBM distributed training on CPU cluster (128 cores). ~2 hours per training run. Retrain daily.
- **Cross-encoder**: Fine-tune on 1M human-rated pairs + 10M implicit pairs. 8x A100 GPU, ~4 hours. Retrain weekly.

## Step 4: Serving & Inference

### Serving Flow

```text
Query arrives (50K QPS)
  → Query Understanding (spell correction, synonym expansion, intent): ~10ms
  → Parallel Retrieval:
      → BM25 (Elasticsearch): ~10ms
      → Dense Retrieval (ScaNN): ~15ms
  → Reciprocal Rank Fusion: ~2ms
  → Feature Assembly (fetch doc features from feature store): ~10ms
  → LambdaMART scoring (1,000 docs): ~5ms
  → Cross-encoder reranking (top-50): ~20ms
  → Re-ranking (freshness, diversity, business rules): ~5ms
  → Total: ~80ms p50, ~150ms p99
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| QPS | 50K peak |
| End-to-end p99 | 300ms |
| Documents indexed | 1B+ |
| Queries/month | 10B+ |
| BM25 index | 500GB inverted index |
| Dense vector index | 1B x 1024-d vectors, 512 ScaNN shards |
| LambdaMART model | ~2,000 trees, ~100MB serialized |
| Cross-encoder | 335M params, ~1.3GB |
| Feature store | 2TB in Redis |

### Infrastructure

- **Elasticsearch**: 30-node cluster, 3 replicas, SSD storage. Handles BM25 retrieval.
- **ScaNN index**: 512 shards on 64 machines (8 shards/machine). Precomputed document embeddings refreshed every 6 hours.
- **Ranking service**: 100 pods on Kubernetes, each handling ~500 QPS. ONNX-optimized LambdaMART for CPU inference.
- **Feature store**: Redis cluster (20 nodes) for hot features, with DynamoDB fallback for cold features.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Test set**: Most recent 7 days of click data, with no training data leakage.
- **Metrics**: NDCG@10 (primary), MRR, Precision@5 per relevance grade.
- **Interleaving experiments**: Online interleaving (team-draft or probabilistic) for rapid comparison of rankers without full A/B test overhead.

### A/B Testing

- **Metrics**: Click-through rate, query success rate (clicked result within top 3), zero-result rate, time-to-first-click, revenue per query.
- **Duration**: 7-14 days minimum. Search behavior has strong weekly patterns.
- **Segments**: Analyze separately for head queries (top 1% by frequency) vs. tail queries. New vs. returning users.

### Monitoring

- **Latency**: Per-stage latency monitoring (retrieval, feature fetch, ranking). Alert if p99 exceeds 250ms.
- **Relevance drift**: Weekly NDCG evaluation on a fixed golden set of 10K queries. Alert if NDCG@10 drops >1%.
- **Index freshness**: Monitor time from document publication to index availability.

## Step 6: Edge Cases & Scale

### Query Understanding

- **Spelling correction**: Use a character-level LSTM or edit-distance based corrector. Log corrected queries for feedback.
- **Query expansion**: Synonym mapping (e.g., "laptop" → "notebook computer"). Use word embeddings to find related terms.
- **Long-tail queries**: 20% of queries are unique. Dense retrieval handles these better than BM25 because it captures semantic similarity beyond exact keyword match.

### Multi-Index Architecture

- Separate indices for different document types (products, articles, listings) with type-specific ranking models. A router classifies the query intent and dispatches to the appropriate index.

### Handling Failures

- **Retrieval failure**: If one retrieval source fails (e.g., dense retrieval timeout), proceed with the other. Never return zero results.
- **Ranker fallback**: If the cross-encoder times out, return LambdaMART results directly.
- **Index lag**: During index rebuilds, serve from the previous index with a staleness penalty on results.

## Common Mistakes

1. **Training on raw clicks without position debiasing**: Users click higher-ranked results regardless of relevance. Without debiasing, the model learns to replicate position bias rather than true relevance.
2. **Over-optimizing for head queries**: 1% of queries drive 20% of traffic. A model that's great on head queries but terrible on tail queries has poor overall quality. Evaluate per-query-length and per-frequency bucket.
3. **Ignoring query-document field matching**: A keyword match in the title is far more relevant than a match in the description. Use field-level BM25 scores as features, not just a single aggregated score.
4. **No semantic retrieval**: BM25 fails on synonym-heavy and paraphrased queries. Dense retrieval captures "affordable wireless headphones" matching "cheap Bluetooth earbuds." Use both.
5. **Stale models**: User behavior shifts (seasonality, trends). A model trained on December data will underperform in July. Retrain at least weekly, ideally daily.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Requirements | 1B docs, 50K QPS, 300ms p99, learning-to-rank framing |
| 3-7 min | Query Understanding | Spell correction, synonym expansion, intent classification |
| 7-12 min | Retrieval | BM25 + dense bi-encoder, RRF fusion, top-1K candidates |
| 12-18 min | Ranking Model | LambdaMART (primary), optional cross-encoder reranker (top-50) |
| 18-22 min | Features & Training | 500+ features, position debiasing, daily retrain pipeline |
| 22-26 min | Serving & Scale | Elasticsearch, ScaNN shards, ONNX inference, feature store |
| 26-30 min | Evaluation & Edge Cases | NDCG@10, interleaving, head vs. tail queries, failure handling |

## Walkthrough

???+ example "Step 1: Requirements"

    Platform with 1B+ searchable documents, 10B+ queries/month, 50K QPS peak. End-to-end latency <300ms p99. Must handle navigational (exact product), informational ("best running shoes"), and transactional ("buy laptop under $1000") query types. Semantic understanding required — synonym expansion, spell correction, query rewriting. Freshness: newly published documents appear in search within 15 minutes. Personalization based on user history and session context.

??? example "Step 2: Metrics"

    | Layer | Metric | Target |
    |-------|--------|--------|
    | Offline ranking | NDCG@10, MRR, ERR | NDCG@10 > 0.75 |
    | Online | CTR, query success rate, zero-result rate | < 1 % zero-result |
    | Business | Revenue per search, long-tail coverage | Segment-level |
    | Position bias | Examined-CTR, IPW-adjusted metrics | Debiased evaluation |

    Interleaving experiments (team-draft) for faster ranking comparisons. Temporal split for evaluation — never random splits. Segment-level reporting by head vs tail queries, query type, product category.

??? example "Step 3: Data & Features"

    10B+ queries/month with click logs, dwell time, reformulations, and purchases. 1M human-rated (0–4) query-document pairs for evaluation. **Query features:** tokens, length, intent (navigational/product/attribute/informational), frequency, embedding. **Document features:** BM25 score, embedding similarity, rating, review count, sales velocity, price (normalized), seller rating, freshness. **Cross features:** historical CTR (debiased), category match, brand match, attribute match, semantic similarity. **User features:** purchase history, brand loyalty, price sensitivity, session context. Position-debiased label generation via inverse propensity weighting.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[User Query] --> B[Query Understanding<br/>Spell + Intent + Expansion]
        B --> C[BM25 Retrieval<br/>Elasticsearch]
        B --> D[Dense Retrieval<br/>Bi-Encoder ANN]
        C --> E[RRF Fusion]
        D --> E
        E --> F[Top-1000 Candidates]
        F --> G[Pre-Ranking<br/>Lightweight GBDT]
        G --> H[Top-200 Candidates]
        H --> I[LambdaMART<br/>2000 trees, depth 8]
        I --> J[Cross-Encoder<br/>Rerank Top-50]
        J --> K[Re-Ranking<br/>Sponsored + Diversity]
        K --> L[Top-40 Results]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Stage 1 — Query Understanding:** spell correction (char-level LSTM or edit distance), synonym expansion, intent classification (~5ms). **Stage 2 — Retrieval:** BM25 (Elasticsearch, 30-node cluster) + dense bi-encoder (E5-Large/BGE-Large, 335M params, ScaNN index with 512 shards). RRF fusion → top-1000 (~20ms). **Stage 3 — Pre-Ranking:** lightweight GBDT on ~50 features, filters to top-200 (~10ms). **Stage 4 — Ranking:** LambdaMART, 2000 trees, depth 8, 500+ features. Directly optimizes NDCG via pairwise LambdaRank loss (~30ms). Optional cross-encoder re-ranker on top-50 for semantic precision. **Stage 5 — Re-Ranking:** sponsored insertion, diversity constraints, freshness boost (~5ms). Total: ~75ms p50, ~150ms p99.

??? example "Step 5: Serving & Monitoring"

    Elasticsearch (30-node cluster, SSD, 3 replicas) for BM25. ScaNN index (512 shards on 64 machines, embeddings refreshed every 6h). Ranking service (100 K8s pods, ONNX-optimized LambdaMART, ~500 QPS each). Redis feature store (20 nodes) with DynamoDB fallback. **Caching:** query results for head queries (15min TTL, ~30 % hit rate), user features (5min TTL), product metadata (1h TTL). **Monitoring:** NDCG@10 on 10K golden queries (alert if drop >1 %), per-stage latency breakdown (alert if p99 >250ms), index freshness, zero-result rate. Graceful degradation: ANN index down → BM25-only; ranker down → pre-ranking scores as final; feature store down → default values.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the search system combine BM25 lexical retrieval with dense bi-encoder retrieval?", "options": ["BM25 is used only as a fallback when dense retrieval fails", "BM25 captures exact keyword matching while dense retrieval captures semantic similarity; together they handle both precise queries and paraphrased/synonym-heavy queries that BM25 alone would miss", "Dense retrieval is always more accurate than BM25", "BM25 is needed to reduce the dimensionality of the query before dense retrieval"], "correct": 1, "explanation": "BM25 excels at exact keyword matching (e.g., &#39;Nike Air Max 90&#39;) but fails on semantically equivalent phrasings like &#39;affordable wireless headphones&#39; matching &#39;cheap Bluetooth earbuds.&#39; Dense retrieval captures these semantic similarities. Reciprocal Rank Fusion merges both ranked lists for comprehensive coverage."}, {"question": "Why is LambdaMART chosen as the primary ranker over a neural cross-encoder for the full candidate set?", "options": ["LambdaMART has higher accuracy than cross-encoders in all cases", "LambdaMART provides ~1ms inference for 1,000 candidates vs. 50ms+ for a cross-encoder, handles tabular features natively, and is interpretable — making it practical for scoring the full candidate set within latency budgets", "Cross-encoders cannot handle more than 100 documents", "LambdaMART requires no training data"], "correct": 1, "explanation": "A cross-encoder jointly encodes (query, document) pairs, which is semantically powerful but extremely slow — 50ms+ per 1,000 candidates. LambdaMART processes all 1,000 candidates in ~1ms using 500+ tabular features, fits within the latency budget, and provides interpretable feature importances. The cross-encoder is optionally applied only to the top-50 as a secondary reranker."}, {"question": "Why must click data be position-debiased before being used to train the ranking model?", "options": ["Position debiasing increases the number of training examples", "Users tend to click higher-ranked results regardless of relevance; without debiasing the model learns to replicate position bias rather than true query-document relevance", "Position debiasing is required to use NDCG as an evaluation metric", "Debiased clicks are needed to compute BM25 scores"], "correct": 1, "explanation": "Position bias is one of the most significant confounders in search ranking. Without inverse propensity weighting or a click model (skip-above/skip-next), the model learns that rank 1 items are inherently more relevant, perpetuating existing ranking errors. Debiasing extracts true relevance signals from noisy click data."}, {"question": "Why is Reciprocal Rank Fusion (RRF) used to combine BM25 and dense retrieval results instead of simply taking the union?", "options": ["RRF is faster to compute than a set union", "RRF normalizes scores across retrieval sources with different scales and produces a single coherent ranking by combining reciprocal ranks, which is more robust than raw score fusion", "RRF guarantees that no duplicate documents appear", "RRF always produces higher NDCG than other fusion methods"], "correct": 1, "explanation": "BM25 scores and dense retrieval similarity scores are on completely different scales and not directly comparable. RRF avoids score normalization issues by converting each result list into reciprocal ranks (1/(k+rank)) and summing them, producing a principled fusion that works well in practice without requiring score calibration."}, {"question": "What is the consequence of training a search ranking model only on head queries (top 1% by frequency)?", "options": ["The model will be faster at inference time", "The model will perform well on popular queries but poorly on the 20% of unique tail queries that represent a large portion of user traffic, resulting in poor overall search quality", "The model will have lower NDCG@10 on all query types", "The model will require more frequent retraining"], "correct": 1, "explanation": "Head queries are highly frequent but structurally different from tail queries — they have abundant click data, clear intent, and many relevant documents. Tail queries (20% of queries are unique) have sparse data and require different matching strategies. A model tuned only to head queries will miss the nuances of tail queries, degrading overall search quality significantly."}]'></div>
