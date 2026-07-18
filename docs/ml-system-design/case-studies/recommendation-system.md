---
title: Design a Recommendation System
tags:
  - ml-system-design
  - case-studies
  - recommendations
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Recommendation System

???+ eli5 "🧸 Explain Like I'm 5"
    A recommendation system is the "you might also like" engine: among 500 million products, find the 20 the specific user is most likely to buy right now. The system works in two stages — first retrieval (narrow 500M items down to ~1000 candidates quickly), then ranking (score those 1000 carefully using a more powerful model). Getting this right at 500M users and 100K requests per second requires combining collaborative filtering, item features, and real-time behavior signals.

## Problem Statement

Design a personalized recommendation system for a large e-commerce platform with 500M+ monthly active users and a catalog of 500M+ products. The system should surface relevant products on the homepage, product detail pages, and post-purchase flows. Latency must stay under 200ms at the 99th percentile while serving 100K+ QPS.

## Clarifying Questions to Ask

- **Business objective**: Are we optimizing for click-through rate, conversion rate, revenue, or long-term customer lifetime value? Different objectives lead to different model formulations.
- **Cold start**: How should we handle new users with no history and new products with no interactions?
- **Real-time signals**: How important is real-time behavioral feedback (e.g., the user just clicked on a category) versus offline historical patterns?
- **Diversity vs. relevance**: Should the system optimize purely for engagement, or should it also promote exploration, new arrivals, and inventory liquidation?
- **Surface constraints**: Are recommendations the same across homepage, PDP, and cart, or does each surface have different constraints (e.g., number of slots, category restrictions)?

## High-Level Architecture

```mermaid
graph LR
    A[User Request] --> B[API Gateway]
    B --> C[User Feature Store]
    B --> D[Candidate Generation]
    D --> E["Recall: ANN Search"]
    D --> F["Recall: Collaborative Filtering"]
    D --> G["Recall: Trending / Rule-Based"]
    E --> H[Ranking Model]
    F --> H
    G --> H
    C --> H
    H --> I[Re-Ranking / Business Rules]
    I --> J[Diversity Filter]
    J --> K[Response to Client]
    
    L[Click/Purchase Events] --> M[Kafka Stream]
    M --> N[Feature Pipeline<br/>Flink/Spark]
    N --> O[Feature Store<br/>Redis + Offline]
    M --> P[Training Data<br/>HDFS/S3]
    P --> Q[Model Training<br/>GPU Cluster]
    Q --> R[Model Registry]
    R --> H

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

This is a **learning-to-rank** problem with a two-stage pipeline: candidate generation (recall) followed by ranking. We can also frame the initial stage as a collaborative filtering problem and the ranking stage as a pointwise prediction of P(purchase | user, item, context).

### Objective Function

- **Primary**: Maximize purchase probability — binary cross-entropy on the label `purchased = 1` vs `0`.
- **Secondary**: Combine with expected revenue using a weighted multi-objective: `score = α * P(purchase) + β * expected_revenue + γ * P(adding_to_cart)`.
- **Implicit feedback**: Treat clicks, add-to-carts, dwell time, and purchases as positive signals with different weights.

### Evaluation Metrics

| Offline | Online |
|---------|--------|
| NDCG@K, Recall@K, MAP | CTR, Conversion Rate, Revenue per session |
| AUC-ROC for purchase prediction | User engagement (sessions/week) |
| Coverage (fraction of catalog recommended) | Diversity metrics (intra-list distance) |

## Step 2: Data

### Data Sources

- **Implicit signals**: Click streams, page views, add-to-cart events, purchases, search queries, wish-list additions (~50B events/day).
- **Explicit signals**: Ratings, reviews, product returns (sparse but high signal).
- **Product metadata**: Title, description, category taxonomy, price, brand, images, seller rating.
- **User profile**: Demographics (if available), account age, historical purchase distribution.
- **Contextual**: Time of day, device type, geographic location, session depth.

### Feature Engineering

- **User features**: 30/60/90-day purchase count, average order value, preferred categories (30-d rolling), session count per week, days since last purchase.
- **Item features**: Popularity (7-day rolling clicks), conversion rate, average rating, review count, price percentile within category, image quality score.
- **Cross features**: User-category affinity score (exponential decay over interactions), user-brand affinity, user-price-range preference.
- **Sequential features**: Last 50 interacted items (as an embedding sequence), last 5 categories browsed, time-weighted interaction vector.

### Labeling

- **Positive**: Purchases (strongest), add-to-carts (medium), clicks (weakest).
- **Negative**: Items shown but not interacted with (implicit negative), with caution — these may be position-biased.
- **Negative sampling**: Sample 4-10 negatives per positive; weight hard negatives (shown but skipped) higher than random negatives.

## Step 3: Model

### Candidate Generation (Recall)

Run three recall strategies in parallel, each returning ~500 candidates:

1. **Two-Tower DNN**: User tower (dense features → 128-d embedding) and item tower (dense features → 128-d embedding). Trained with softmax loss over batch negatives. Use ScaNN or Faiss for approximate nearest neighbor (ANN) lookup over the 500M item embedding index.
2. **Collaborative Filtering (ALS)**: Matrix factorization on the user-item interaction matrix. Good for capturing latent factors and popular co-occurrence patterns. Serves as a diversity-rich recall source.
3. **Rule-based / trending**: Trending items in user's top categories, new arrivals from preferred brands, items from abandoned cart. Ensures fresh and business-critical content.

### Ranking Model

- **Architecture**: A multi-task deep neural network with shared bottom layers and task-specific tower heads.
  - Shared bottom: 5-layer MLP (1024 → 512 → 256 → 128 → 64) with batch normalization and ReLU.
  - Task heads: Purchase prediction (sigmoid), click prediction (sigmoid), expected revenue (regression).
  - Cross features computed via a Cross Network (DCN-V2 style) in parallel with the DNN, then concatenated.
- **Why this model**: Multi-task learning shares signal across correlated objectives — a click tells you something about purchase intent, and a purchase tells you something about future engagement. DCN-V2 captures explicit feature interactions without manual engineering. The architecture handles 500+ sparse and dense features efficiently.
- **Training**: Distributed training on a GPU cluster (e.g., 8x A100), Adam optimizer, learning rate warmup + cosine decay. Batch size 4096. Retrain daily on the last 30 days of data with 7-day validation window.

### Model Size & Latency

- ~50M parameters. Inference cost: ~2ms per sample on a GPU, ~10ms on CPU with ONNX optimization. Budget for ranking 500 candidates: 50ms.

## Step 4: Serving & Inference

### Serving Architecture

```text
User Request (100K QPS)
    → API Gateway (rate limiting, auth)
    → User Feature Fetch (Redis, <5ms p99)
    → Candidate Generation (3 parallel recall sources, <30ms)
    → Feature Join (enrich candidates with item features from Feature Store)
    → Ranking Model Inference (ONNX Runtime on CPU, <50ms for 500 items)
    → Re-ranking (business rules, diversity, freshness boost)
    → Return top 20-50 items
```

### Key Design Decisions

- **Feature Store**: Redis for hot user features (last-session, real-time counts). DynamoDB/Cassandra for cold features. Precomputed item embeddings stored in Faiss index shards.
- **Model serving**: ONNX Runtime with batched inference. Deploy on Kubernetes with HPA (horizontal pod autoscaler) targeting 70% CPU utilization. Each pod handles ~2K QPS.
- **Caching**: Cache user feature vectors and recall results for 60 seconds per user session. Cache popular item rankings (top 10K items) with 5-minute TTL.
- **Fallback**: If model inference times out (>100ms), fall back to popularity-based ranking.

### Scale Numbers

| Metric | Value |
|--------|-------|
| QPS | 100K peak |
| P99 latency (end-to-end) | 200ms |
| Candidate generation | 30ms |
| Feature fetch | 5ms |
| Ranking inference | 50ms |
| Re-ranking | 10ms |
| Items in catalog | 500M |
| Users | 500M MAU |
| Training data | ~50B events/day |
| Model parameters | ~50M |
| Faiss index shards | 128 shards, 4GB each |

## Step 5: Evaluation & Iteration

### Offline Evaluation

- Hold-out test set: last 7 days of data, with no future data leakage.
- Metrics: NDCG@20, Recall@50, AUC for purchase prediction. Monitor per-segment performance (new users, power users, long-tail items).

### A/B Testing

- **Experiment framework**: Run on 5-10% traffic per variant. Minimum experiment duration: 7 days to capture weekly patterns.
- **Key metrics**: Revenue per session, conversion rate, CTR, diversity score, user return rate (7-day).
- **Guardrail metrics**: Page load time, recommendation latency, bounce rate. If guardrails breach, auto-rollback.
- **Iterative cycle**: Offline training → shadow deployment (1% traffic, log-only) → canary (5%) → full rollout.

### Monitoring

- **Data drift**: Monitor feature distribution shifts (KS test on key features daily). Alert if click-through distribution changes >5%.
- **Model staleness**: Track prediction score distribution; if it flattens or shifts dramatically, trigger retraining.
- **Business metrics**: Daily dashboard for revenue, conversion, catalog coverage.

## Step 6: Edge Cases & Scale

### Cold Start

- **New users**: Use demographic features (if available), device type, referral source, and popularity-based recommendations. Transition to personalized within 3-5 interactions using a bandit-style exploration approach.
- **New items**: Bootstrap with metadata features (title, category, price). Use a content-based model to find nearest neighbors in the existing item embedding space. Boost new item visibility by 10-20% in the re-ranking stage for the first 7 days.

### Scalability

- **Faiss index**: Sharded across 128 machines. Rebuilt every 4 hours incrementally. ANN search latency: 5ms for top-500 from 500M items.
- **Feature store**: Redis cluster with 30 nodes, ~2TB total. Replication factor 3 for hot features.
- **Model serving**: 50 pods behind a load balancer. Scale-up triggered at 70% CPU. Scale-down with 10-minute cooldown.

### Fairness & Bias

- Monitor recommendation distribution across seller sizes. Avoid a popularity feedback loop where only top sellers get recommended. Implement a minimum exposure guarantee for long-tail items.

## Common Mistakes

1. **Optimizing only for CTR**: Clicks don't equal value. Users may click on clickbait but purchase elsewhere. Optimize for purchase or revenue, not just engagement.
2. **Ignoring position bias**: Items shown first get more clicks regardless of relevance. Use position-aware models or inverse propensity weighting during training.
3. **No diversity mechanism**: Pure relevance optimization leads to filter bubbles and repetitive recommendations. Add diversity constraints (MMR or DPP) in re-ranking.
4. **Stale features**: Using features computed hours ago when real-time signals (last 5 clicks) are far more predictive. Invest in a streaming feature pipeline.
5. **Skipping the candidate generation stage**: Trying to rank all 500M items with the full model is computationally infeasible. Always have a fast recall stage first.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Requirements | 500M users, 500M items, 200ms p99, 100K QPS |
| 3-7 min | ML Framing | Two-stage: recall + ranking. Multi-objective: purchase + revenue + engagement |
| 7-12 min | Data & Features | 50B events/day. User/item/cross/sequential features. Weighted labels |
| 12-20 min | Model Architecture | Two-tower ANN recall, DCN-V2 multi-task ranker. 50M params |
| 20-24 min | Serving | Feature Store (Redis), ONNX inference, Faiss ANN, caching strategy |
| 24-27 min | Evaluation & Iteration | NDCG@K offline, A/B tests with guardrails, monitoring drift |
| 27-30 min | Edge Cases & Scale | Cold start (users + items), fairness, popularity feedback loop |

## Walkthrough

???+ example "Step 1: Requirements"

    E-commerce platform with 500M+ MAU and 500M+ products. Serves 100K QPS peak with end-to-end latency <200ms p99. Two-stage pipeline required — no single model can score 500M items per request. Multi-objective optimization: purchase probability, expected revenue, and engagement. Cold start for new users (no history) and new products (no interactions). Must handle position bias, popularity feedback loops, and fairness across seller sizes.

??? example "Step 2: Metrics"

    | Layer | Metric | Purpose |
    |-------|--------|---------|
    | Offline | NDCG@20, Recall@50, AUC-ROC | Ranking quality, coverage |
    | Online | CTR, conversion rate, revenue/session | Business impact |
    | Coverage | % of catalog recommended | Long-tail health |
    | Diversity | Intra-list distance, category spread | Filter bubble prevention |

    Guardrail metrics: page load time, recommendation latency, bounce rate. Position-debiased evaluation using inverse propensity weighting.

??? example "Step 3: Data & Features"

    50B events/day from click streams, add-to-carts, purchases, wish-lists. Product catalog with title, description, category, price, brand, images, seller rating. **User features:** 30/60/90-day purchase count, average order value, preferred categories (rolling 30d), session count per week. **Item features:** popularity (7d rolling), conversion rate, avg rating, review count, price percentile, image quality. **Cross features:** user-category affinity (exponential decay), user-brand affinity, user-price-range preference. **Sequential features:** last 50 interactions as embedding sequence. Negative sampling: 4–10 negatives per positive, hard negatives weighted higher.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[User Request] --> B[Candidate Generation]
        B --> C[Two-Tower ANN<br/>Faiss/ScaNN]
        B --> D[ALS Matrix<br/>Factorization]
        B --> E[Trending /<br/>Rule-Based]
        C --> F[~500 candidates]
        D --> F
        E --> F
        F --> G[Ranking<br/>DCN-V2 Multi-Task]
        G --> H[Re-Ranking<br/>Diversity, Business Rules]
        H --> I[Top 20-50 Items]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Stage 1 — Recall:** Two-Tower DNN (user/item → 128-d embeddings, softmax loss with batch negatives) + ALS matrix factorization + trending/rule-based. Each returns ~500 candidates; total ~1500 merged. ANN via Faiss/ScaNN over 500M item embeddings (128 shards, 4 GB each). **Stage 2 — Ranking:** DCN-V2 multi-task (purchase, click, revenue prediction), ~50M params, cross network + 5-layer MLP shared bottom. Training on 50B events, distributed on 8× A100 GPUs, daily retrain. **Stage 3 — Re-ranking:** diversity (MMR), freshness boost, business rules.

??? example "Step 5: Serving & Monitoring"

    Pipeline: user feature fetch from Redis (<5ms) → 3 parallel recall sources (<30ms) → feature join → DCN-V2 ONNX inference (~50ms for 500 items) → re-ranking (~10ms) → total <200ms p99. Feature store: Redis (30 nodes, 2 TB) for hot features, DynamoDB fallback. **Caching:** user feature vectors + recall results (60s TTL), popular item rankings (5min TTL). **Monitoring:** NDCG on 7-day holdout, daily AUC, data drift (KS test on key features), prediction score distribution. A/B tests run 7+ days with automated rollback on guardrail breaches. Cold start: bandit exploration for new users (3–5 interactions to personalize), content-based item bootstrapping + 10–20 % visibility boost for new items.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the recommendation system use a two-stage pipeline (candidate generation + ranking) instead of ranking all 500M items directly?", "options": ["Two-stage pipelines are easier to debug", "Ranking all 500M items with a complex model is computationally infeasible at 100K QPS; the fast recall stage narrows candidates to ~500, making full ranking tractable within latency budgets", "Two-stage pipelines always produce better recommendations", "The ranking model cannot accept more than 500 items as input"], "correct": 1, "explanation": "With 500M items and 100K QPS, scoring every item with the full ranking model would require 50 trillion inferences per second. Candidate generation (Two-Tower ANN, collaborative filtering, trending) rapidly narrows the pool to ~500 items in ~30ms, after which the expensive ranking model scores them in ~50ms."}, {"question": "Why is inverse propensity weighting (position debiasing) important when training on click data?", "options": ["It makes the training data smaller and faster to process", "Users click higher-ranked results regardless of true relevance, so without debiasing the model learns to replicate position bias rather than learning actual relevance signals", "It increases the number of positive training examples", "It prevents the model from overfitting to popular items"], "correct": 1, "explanation": "Position bias means items shown first get more clicks even if they are less relevant than lower-ranked items. Without debiasing, the model learns that high-ranked items are always better, creating a feedback loop. Inverse propensity weighting down-weights clicks on high-ranked items to counteract this bias."}, {"question": "What is the primary risk of optimizing only for CTR in a recommendation system?", "options": ["CTR is too expensive to compute at scale", "Users may click on clickbait but purchase elsewhere, so high CTR does not translate to revenue; optimizing for purchase or revenue aligns model objectives with business outcomes", "CTR cannot be measured in real-time", "CTR optimization requires too many negative samples"], "correct": 1, "explanation": "CTR measures engagement, not value. A sensational or misleading product title may drive clicks but not purchases. By optimizing for purchase probability or expected revenue, the system learns to recommend items that drive actual business outcomes rather than mere curiosity clicks."}, {"question": "Why does the system use a content-based model for new items (no interaction data) rather than waiting for engagement data to accumulate?", "options": ["Content-based models are more accurate than collaborative filtering", "New items have zero interactions so collaborative filtering has no signal; content-based features (title embeddings, category, price) allow finding nearest neighbors in the existing item embedding space to bootstrap recommendations", "Waiting for engagement data is illegal under consumer protection laws", "Content-based models require less infrastructure"], "correct": 1, "explanation": "Collaborative filtering and embedding-based recall depend on interaction data that new items lack entirely. Content-based features (title, category, price, brand) allow the system to represent new items in the same embedding space as existing items by finding semantically similar products, enabling immediate recommendation while engagement data accumulates."}, {"question": "Why is a diversity mechanism like Maximal Marginal Relevance (MMR) necessary in the re-ranking stage?", "options": ["MMR reduces the computational cost of ranking", "Pure relevance optimization creates filter bubbles where users see repetitive recommendations; MMR penalizes items too similar to already-selected ones, promoting variety and long-term engagement", "MMR is required by the learning-to-rank loss function", "MMR increases click-through rate on every request"], "correct": 3, "explanation": "Without diversity constraints, the ranking model tends to select very similar items (e.g., five nearly identical blue shirts) because they all score highly on relevance. MMR adds a penalty for similarity to already-selected items, ensuring the final list covers different categories, brands, and price points — improving user satisfaction and long-term engagement."}]'></div>
