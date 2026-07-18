---
title: "45-Min Walkthrough: E-Commerce Search Ranking"
tags:
  - ml-system-design
  - mock-interviews
  - search-ranking
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# 45-Min Walkthrough: E-Commerce Search Ranking

A timed, minute-by-minute script simulating a real 45-minute ML system design interview for a search ranking system at an e-commerce platform.

???+ eli5 "🧸 Explain Like I'm 5"
    This walkthrough shows a 45-minute e-commerce search ranking interview — one of the most common system design questions at Amazon, Etsy, and similar companies. Search ranking is harder than recommendation because the query adds a third dimension: you must model relevance between a user, a query, and a product simultaneously. The walkthrough shows how to structure retrieval, scoring, and business rule injection within the time limit.

## Scenario

> **Company**: A large e-commerce platform with 500M+ products, 200M monthly active users, and 1B+ search queries per day.
> **Ask**: Design a search ranking system that returns relevant products for user queries, ranked by relevance and purchase intent.
> **Constraints**: P99 latency < 200ms, must handle diverse query types (navigational, product, informational), support personalization, and integrate sponsored results without degrading organic relevance.

---

## Format Overview

| Phase | Time | Focus |
|-------|------|-------|
| Clarification | 0–5 min | Query types, scale, personalization, sponsored integration |
| Metrics | 5–10 min | Ranking metrics, business metrics, position bias |
| Data | 10–18 min | Query logs, product catalog, implicit feedback, label generation |
| Features | 18–25 min | Query, product, interaction, and user features |
| Model | 25–33 min | Multi-stage: retrieval → pre-ranking → ranking → re-ranking |
| Serving | 33–40 min | Query understanding, latency budget, caching |
| Evaluation | 40–45 min | Offline eval, online A/B, monitoring |

---

## Minute-by-Minute Script

### Phase 1: Problem Clarification (Minutes 0–5)

**Interviewer Prompt**:

> "Design a search ranking system for our e-commerce platform. Users type queries and should see relevant products ranked by relevance and purchase intent."

**Good Candidate Response**:

Before I design the system, let me clarify a few dimensions:

1. **Query types**: I'd expect several query categories:
   - **Navigational**: "Nike shoes" (brand-specific)
   - **Product**: "running shoes size 10" (specific product intent)
   - **Attribute**: "red dress under $50" (filtered search)
   - **Informational**: "best laptop for students" (research intent)
   
   Do we treat these differently, or use one model for all?

2. **Scale**: 500M products and 1B queries/day means we need ~12K QPS average, probably 50K+ at peak. Is that right?

3. **Personalization**: How much should results be personalized? Just based on search context, or also user purchase history and preferences?

4. **Sponsored results**: Do we need to integrate ads/sponsored listings? How do they interact with organic ranking?

5. **Multi-language**: Is this a single-language marketplace or global?

6. **Latency**: I'll assume < 200ms at P99. Is the budget for the full pipeline (query understanding + retrieval + ranking)?

7. **Freshness**: How quickly do new products appear in search? Real-time or is there an indexing delay?

**Average Candidate Response**:

We need to show relevant products when users search. I'd use BM25 for text matching and then a learning-to-rank model to re-rank the results. We'd train the model on click data.

**What's Wrong**: Doesn't ask about query types, personalization, sponsored results, or scale. Proposes a solution without understanding the problem space.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How would you handle different query types?" | Query intent classification first. Navigational queries can use exact match boosting. Product queries use the full ranking pipeline. Informational queries might benefit from showing buying guides alongside products. |
| "Sponsored results should appear in positions 1, 4, and 8." | I'd treat sponsored as a constraint in the re-ranking stage. The organic ranker scores all candidates, then the re-ranker inserts sponsored results at the required positions while minimizing relevance loss. |
| "New products should appear within 15 minutes." | This means our index needs near-real-time updates. Use a streaming pipeline (Kafka) to update the inverted index and embedding index incrementally rather than waiting for a full batch rebuild. |

---

### Phase 2: Metrics (Minutes 5–10)

**Interviewer Prompt**:

> "Good questions. Assume all query types, 50K peak QPS, moderate personalization, sponsored positions at 1/4/8, and < 200ms latency. How would you evaluate this system?"

**Good Candidate Response**:

I'd decompose metrics into three layers.

**Offline Ranking Metrics**:

| Metric | What It Measures | Why It Matters |
|--------|-----------------|----------------|
| **NDCG@10** | Ranking quality — are relevant items near the top? | Primary ranking metric. Position-aware: getting #1 right matters more than #10. |
| **MRR (Mean Reciprocal Rank)** | How quickly users find what they want | Captures the "first relevant result" position |
| **Precision@K** | Fraction of top-K results that are relevant | Useful for attribute queries where there's one right answer |
| **Recall@K** | Fraction of all relevant items in top-K | Important for exploratory queries |

**Online Product Metrics**:

| Metric | What It Measures | Why It Matters |
|--------|-----------------|----------------|
| **CTR** | Do users click on results? | Immediate relevance signal (but biased by position) |
| **Add-to-Cart Rate** | Do clicks convert to intent? | Stronger signal than CTR alone |
| **Purchase Rate** | Do searches lead to purchases? | Ultimate conversion metric |
| **Search Abandonment** | % of queries with no clicks | Indicates poor relevance |
| **Zero-Result Rate** | % of queries returning nothing | Indicates coverage gaps |

**Business Metrics**:

| Metric | What It Measures |
|--------|-----------------|
| **Revenue per Search** | Total revenue / total searches |
| **Long-tail Coverage** | % of products receiving at least 1 impression/month |
| **Seller Satisfaction** | Are sellers' products being surfaced? |

**Position Bias**: CTR is biased by position — items in position 1 get clicked more regardless of relevance. To address this:
- Use **inverse propensity weighting** — weight clicks by 1/P(position)
- Use **interleaving experiments** — mix results from two rankers and measure relative clicks
- Track **examined-CTR** — CTR conditioned on the user scrolling to that position

**Average Candidate Response**:

We'd measure CTR and conversion rate. If users click on the top results and buy things, the ranking is good. We could also look at precision and recall.

**What's Wrong**: Doesn't discuss position bias. Doesn't decompose metrics into offline/online/business. Doesn't mention NDCG or MRR.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you handle position bias in training data?" | Inverse propensity weighting: when a user clicks on an item in position 3, weight that training example by 1/P(examine position 3). P(examine) can be estimated from a randomized experiment or from the cascade model. |
| "What if CTR goes up but purchases go down?" | That's clickbait — items that attract clicks but don't convert. It could mean the model is optimizing for attractive titles/thumbnails rather than true relevance. I'd add purchase-rate as a guardrail metric. |
| "How do you evaluate long-tail queries?" | Separate metrics for head queries (high volume) and tail queries (low volume). Long-tail queries are harder and more important — they're where users have specific intent. Report NDCG separately for each bucket. |

---

### Phase 3: Data Strategy (Minutes 10–18)

**Interviewer Prompt**:

> "Good metric framework. Let's talk about data — what signals do you use and how do you generate training labels?"

**Good Candidate Response**:

**Data Sources**:

| Source | Signals | Volume |
|--------|---------|--------|
| Query logs | Query text, timestamp, user ID, session ID, device | 1B/day |
| Click logs | Query-product clicks, position, dwell time | ~5B events/day |
| Purchase logs | Query → add-to-cart → purchase attribution | ~50M/day |
| Product catalog | Title, description, attributes, category, price, images, reviews, seller rating | 500M products |
| User profiles | Purchase history, browse history, brand preferences, price sensitivity | 200M users |

**Label Generation — The Hardest Part**:

The quality of the ranking model depends entirely on the quality of training labels. For search, labels come from implicit feedback, which is noisy and biased.

**Approach 1: Click-based labels**
```text
For each (query, product) pair:
  label = f(clicks, position, dwell_time, purchases)

Label signal hierarchy:
  purchase > add-to-cart > long dwell time (>30s) > click > impression (no click)

Challenge: clicks are biased by position and presentation (title, image, price)
Solution: position-debiased labels using inverse propensity weighting
```

**Approach 2: Human judgments**
```text
For a sample of queries:
  Human raters judge each result on a 4-point scale:
    4: Perfect match (exactly what the user wants)
    3: Excellent match (good result)
    2: Fair match (acceptable but not ideal)
    1: Bad match (irrelevant)

Used for: offline evaluation, calibration, and training data for rare queries
```

**Handling Data Quality**:

| Issue | Solution |
|-------|----------|
| Position bias in clicks | Inverse propensity weighting, cascade model |
| Presentation bias (title, image) | Include presentation features in the model so it learns to account for them |
| Click spam / bots | Filter by session patterns, device fingerprints |
| Query reformulations | Attribute clicks to the final query in a session |
| Sparse labels for tail queries | Use human judgments, transfer learning from head queries |

**Average Candidate Response**:

We'd use click data as labels — if users click on a product, that's a positive example. If they don't click, that's a negative example. We'd train the model on these labels.

**What's Wrong**: Treats all clicks as equal positives and non-clicks as equal negatives. Doesn't discuss position bias, presentation bias, or the label signal hierarchy. No mention of human judgments.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you handle the fact that non-clicks aren't necessarily negatives?" | A non-click could mean: (1) the result was bad (true negative), (2) the user didn't scroll to it (position bias), (3) the user found what they needed from the snippet (satisfied without clicking). Use position-aware modeling and consider "examined but not clicked" as a stronger negative signal than "impressed but not examined." |
| "How do you get labels for tail queries with very few clicks?" | Three strategies: (1) human evaluation — expensive but high quality, (2) transfer learning — train on head queries and fine-tune on tail, (3) semantic similarity — use embedding similarity between the query and product as a weak label. |
| "What about session-based labels?" | Attribute the purchase to the last query in the session, not just the clicked query. If a user searches "running shoes," clicks some results, reformulates to "Nike running shoes," and then buys — the purchase should be attributed to the second query. |

---

### Phase 4: Feature Engineering (Minutes 18–25)

**Interviewer Prompt**:

> "Good data strategy. Now let's talk about specific features you'd use for the ranking model."

**Good Candidate Response**:

I'd organize features into four categories.

**1. Query Features**:
```text
- query_tokens: tokenized query text
- query_length: number of tokens
- query_type: classified intent (navigational/product/attribute/informational)
- query_popularity: how often this query appears (log-scaled)
- query_category: predicted product category
- query_brand: extracted brand name (if any)
- is_spell_corrected: whether query was auto-corrected
- is_refined: whether this is a reformulation of a previous query
```

**2. Product Features**:
```text
- text_relevance_bm25: BM25 score between query and product title/description
- text_relevance_embedding: cosine similarity between query embedding and product embedding
- product_rating: average review rating (1-5)
- review_count: number of reviews (log-scaled)
- sales_velocity: units sold in last 30 days (normalized by category)
- price_normalized: price relative to category average
- seller_rating: seller trust score
- is_prime: fulfillment quality indicator
- image_quality_score: predicted image appeal
- product_age: days since listing
```

**3. Query-Product Interaction Features**:
```text
- historical_ctr: CTR of this product for this query (if available)
- category_match: whether product category matches query category
- brand_match: whether product brand matches query brand
- attribute_match: matching attributes (color, size, etc.)
- price_match: does the price match query intent ("under $50")
- semantic_similarity: embedding-based similarity score
```

**4. User Features**:
```text
- user_purchase_history: category/brand preferences
- user_price_sensitivity: average price of purchases
- user_brand_loyalty: how often user buys the same brand
- user_session_context: previous queries in this session
- user_device: mobile vs desktop (affects presentation preferences)
- user_location: for shipping/delivery relevance
```

**Feature Computation Strategy**:

| Feature Type | Computation | Freshness |
|--------------|-------------|-----------|
| Text relevance (BM25) | Pre-computed at index time | Updated on product change |
| Embedding similarity | Pre-computed (query embedding → ANN search) | Updated on model retrain |
| Behavioral (CTR, sales) | Batch (daily) + streaming aggregation | Hourly |
| User features | Batch (daily) + session-level real-time | Per-session |
| Cross features | Computed at serving time (join) | Real-time |

**Average Candidate Response**:

We'd use BM25 to match query terms with product titles. We'd also use the product rating, price, and number of reviews. For personalization, we'd look at the user's purchase history.

**What's Wrong**: Only basic features. No embedding-based similarity, no cross features, no discussion of feature computation freshness.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you compute embedding similarity at scale?" | Pre-compute product embeddings offline and store in an ANN index (FAISS). At query time, encode the query and do ANN retrieval to get the top-K most similar products by embedding. This gives us semantic similarity without computing pairwise scores. |
| "How do you handle feature freshness?" | Three tiers: (1) static features (product metadata) — updated on change, (2) behavioral features (CTR, sales) — hourly batch + streaming, (3) session features (user context) — real-time. The ranking model sees a mix of fresh and slightly stale features. |
| "What cross features matter most?" | Query-brand match, query-category match, and user-brand affinity are the most predictive. Also user-price-sensitivity × product-price — a price-sensitive user shouldn't see luxury items. |

---

### Phase 5: Model Architecture (Minutes 25–33)

**Interviewer Prompt**:

> "Solid features. Walk me through the model architecture."

**Good Candidate Response**:

I'd use a **four-stage pipeline**, with each stage trading off latency for model complexity.

```text
Query
  → Stage 1: Query Understanding (spell check, expansion, intent)
  → Stage 2: Retrieval (~1000 candidates from 500M products)
  → Stage 3: Pre-Ranking (lightweight model, ~200 candidates)
  → Stage 4: Ranking (full model, score all 200)
  → Stage 5: Re-Ranking (business rules, diversity, sponsored)
  → Response (top 40 results)
```

**Stage 1: Query Understanding** (~5ms)
- Spell correction (edit distance + context-aware model)
- Query expansion (add synonyms, related terms)
- Intent classification (navigational / product / attribute / informational)
- Query rewriting for zero-result queries

**Stage 2: Retrieval** (~20ms)
Two parallel retrieval paths, then merge:

| Path | Method | What It Catches |
|------|--------|-----------------|
| Lexical | BM25 on inverted index | Exact keyword matches |
| Semantic | ANN search on query/product embeddings | Conceptual matches |

**Merge**: Reciprocal Rank Fusion (RRF) — combine the two ranked lists:
```text
RRF_score(d) = Σ 1 / (k + rank_i(d))   for each retrieval path i
```

**Stage 3: Pre-Ranking** (~10ms)
- Lightweight model (logistic regression or small GBDT) on ~50 features
- Reduces 1000 → 200 candidates
- Purpose: cheap filtering so the expensive ranker only sees good candidates

**Stage 4: Ranking** (~30ms)
The core model. I'd use a **LambdaMART** or **neural LTR model**.

**Option A: LambdaMART (Gradient Boosted Trees)**
```text
- Input: ~200 features per (query, product) pair
- Output: relevance score
- Loss: LambdaRank (directly optimizes NDCG)
- Pros: Fast inference, interpretable, works well on tabular data
- Cons: Limited to hand-crafted features
```

**Option B: Neural LTR (DCN-v2 or Transformer-based)**
```text
- Input: query tokens + product features + cross features
- Architecture: Deep & Cross Network
  → Embedding layer (categorical features)
  → Cross layers (explicit feature interactions)
  → Deep layers (implicit interactions)
  → Output: relevance score
- Pros: Can learn from raw features, captures complex interactions
- Cons: Slower inference, harder to debug
```

**My choice**: LambdaMART as the primary model, with a neural model as a second-pass re-ranker for the top 50 candidates. This gives us the speed of GBTs with the expressiveness of neural for the final ranking.

**Stage 5: Re-Ranking** (~5ms)
- Insert sponsored results at positions 1, 4, 8
- Diversity: ensure results span multiple brands/sellers
- Freshness boost: slightly boost new products for exploration
- Business rules: boost private-label products, suppress out-of-stock

**Average Candidate Response**:

I'd use BM25 to retrieve candidate products, then re-rank them with a learning-to-rank model. We could use LambdaMART or a neural network. The model would be trained on click data.

**What's Wrong**: Only two stages (no query understanding, no pre-ranking). Doesn't discuss the tradeoff between stages or why multi-stage is needed.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "Why four stages instead of two?" | Each stage reduces the candidate set with increasing model complexity and decreasing latency budget. Retrieval must be fast (500M → 1000), so it uses cheap methods. Ranking can be slower (200 items) so it uses complex models. This is a classic latency-quality tradeoff. |
| "How do you train the ranker?" | LambdaMART uses a pairwise loss that directly optimizes NDCG. Training data comes from human judgments (for evaluation) and position-debiased click data (for scale. Use a combination: human labels for head queries, click-based labels for tail queries. |
| "What about query-document transformers like BERT?" | Cross-encoder models (BERT over [query, product_title]) give the best relevance but are too slow for all 200 candidates. Use them as a final re-ranker on the top 20-50 candidates. This is the "neural re-ranker" in Stage 4. |

---

### Phase 6: Serving (Minutes 33–40)

**Interviewer Prompt**:

> "Good model architecture. How does this run in production at 50K QPS?"

**Good Candidate Response**:

**Serving Pipeline**:

```text
User Query
  → Load Balancer
  → Search Service
    → Query Understanding (~5ms)
      → Spell correction, expansion, intent
    → Retrieval (~20ms)
      → BM25: inverted index (Elasticsearch) → top 500
      → Semantic: ANN index (FAISS) → top 500
      → Merge via RRF → top 1000
    → Pre-Ranking (~10ms)
      → Lightweight GBDT model → top 200
    → Feature Assembly (~5ms)
      → Fetch user features from Redis
      → Compute cross features
    → Ranking (~30ms)
      → LambdaMART scores all 200
    → Re-Ranking (~5ms)
      → Sponsored insertion, diversity, business rules
    → Response: top 40 products with metadata
Total: ~75ms (within 200ms budget)
```

**Latency Budget**:

| Component | Latency | Optimization |
|-----------|---------|--------------|
| Query understanding | 5ms | Pre-cached common queries |
| BM25 retrieval | 10ms | Elasticsearch with pre-built index |
| ANN retrieval | 10ms | FAISS with IVF-PQ, pre-computed embeddings |
| Pre-ranking | 10ms | Small model, batch inference |
| Feature assembly | 5ms | Redis multi-get, pre-computed cross features |
| Ranking | 30ms | LambdaMART is fast, batch scoring |
| Re-ranking | 5ms | Simple rules, no ML |
| **Total** | **~75ms** | **Well under 200ms** |

**Caching Strategy**:

| Cache | What | Hit Rate | TTL |
|-------|------|----------|-----|
| Query result cache | Full search results for head queries | ~30% | 15 min |
| Embedding cache | Query embeddings | ~50% | 1 hour |
| Feature cache | User features | ~80% | 5 min |
| Product cache | Product metadata | ~90% | 1 hour |

**Graceful Degradation**:
- If ANN index is down: use BM25 only (degraded semantic matching)
- If ranking model is down: use pre-ranking scores as final scores
- If feature store is down: use default feature values (reduce personalization)
- If everything is down: return BM25 results directly from Elasticsearch

**Average Candidate Response**:

We'd use Elasticsearch for retrieval and deploy the ranking model with TensorFlow Serving. We'd cache results for popular queries.

**What's Wrong**: Doesn't break down the pipeline stages. No latency budget. Mentions only one caching layer.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you update the index for new products?" | Near-real-time indexing: new products are streamed via Kafka to the indexing pipeline. BM25 index updates in ~1 minute. Embedding index is updated in batch every hour (ANN index rebuilds are expensive). For very new products, use text-only retrieval until embeddings are computed. |
| "How do you handle 50K QPS?" | Horizontal scaling: multiple replicas of each service. Elasticsearch handles this natively. FAISS supports sharding across multiple index servers. Caching absorbs ~30% of head queries. Auto-scaling based on QPS metrics. |
| "What about personalization latency?" | User features are pre-computed and cached in Redis. Session-level features (current session context) are computed from the session store. The ranking model doesn't need to re-compute user features — it just looks them up. |

---

### Phase 7: Evaluation & Monitoring (Minutes 40–45)

**Interviewer Prompt**:

> "Almost out of time. How would you evaluate this system and monitor it in production?"

**Good Candidate Response**:

**Offline Evaluation**:

- **Human-judged test set**: 10K+ queries with human relevance judgments on a 4-point scale. This is the gold standard for offline NDCG evaluation.
- **Temporal split**: For click-based models, train on weeks 1-3, test on week 4. Never random splits.
- **Segment-level evaluation**: Report metrics separately for head queries, tail queries, navigational, product, and attribute queries. Aggregate metrics can hide regressions in specific segments.

**Online Evaluation**:

- **Interleaving**: Faster than A/B testing for ranking comparison. Mix results from two rankers in the same SERP and measure relative clicks. Converges 10x faster than A/B tests.
- **A/B testing**: For final validation before full rollout. Measure CTR, add-to-cart, purchase rate, revenue per search.
- **Gradual rollout**: 1% → 5% → 20% → 50% → 100% with automated rollback.

**Production Monitoring**:

| Monitor | What to Track | Alert Threshold |
|---------|---------------|-----------------|
| Zero-result rate | % of queries with no results | > 1% (indicates index or query understanding issues) |
| Search abandonment | % of queries with no clicks | > 30% |
| Position-weighted CTR | CTR adjusted for position bias | > 10% drop week-over-week |
| Long-tail coverage | % of products with impressions | Drop > 5% |
| Latency | P50, P95, P99 per pipeline stage | P99 > 200ms |
| Feature freshness | Age of behavioral features | > 2 hours stale |
| Model staleness | Days since last model retraining | > 3 days |

**Feedback Loop**:
- Click/purchase signals feed back into training data
- Human judgments updated quarterly for the evaluation set
- New query patterns detected and added to the test set
- Model retrained weekly with fresh click data

**Average Candidate Response**:

We'd run A/B tests comparing the new model to the old one. If CTR and conversion improve, we roll it out. We'd monitor accuracy on a dashboard.

**What's Wrong**: Only A/B testing. No offline evaluation, no interleaving, no monitoring for zero-result rate or long-tail coverage.

---

## Common Mistakes

1. **Ignoring query understanding**: The best ranking model can't fix a misspelled or misunderstood query. Spell correction, query expansion, and intent classification are table stakes.

2. **Treating all clicks as positive labels**: Clicks are biased by position, presentation, and user behavior. Position-debiased labels are essential for training a good ranker.

3. **No multi-stage pipeline**: Trying to score 500M products with a single model is impossible. Multi-stage (retrieval → pre-ranking → ranking → re-ranking) is the standard.

4. **Ignoring position bias**: CTR is not a pure relevance signal. Items in position 1 get clicked more. Use inverse propensity weighting or interleaving.

5. **Only optimizing for head queries**: Head queries are easy and high-volume. Tail queries are harder and often more important (specific intent). Report metrics separately for each.

6. **No semantic retrieval**: BM25 alone misses conceptual matches. "laptop for video editing" won't match a product titled "MacBook Pro 16-inch M3" via BM25. Semantic retrieval catches these.

7. **Ignoring sponsored result integration**: Ads are a business requirement. If you don't discuss how to integrate them without degrading organic relevance, you're missing a key constraint.

8. **No caching strategy**: At 50K QPS, caching head queries can absorb 30%+ of traffic. Not discussing caching is a red flag.

9. **Random train/test split**: Search data is temporal. Random splits let the model see future queries in training. Always use temporal splits.

10. **No monitoring for zero-result rate**: Zero-result queries indicate gaps in retrieval or query understanding. They should be monitored and investigated.

---

## Scoring Rubric

### Strong Hire

- [ ] Asks about query types, personalization, sponsored integration, and scale before designing
- [ ] Defines a complete metric hierarchy with NDCG, position-bias-aware online metrics, and business metrics
- [ ] Discusses label generation in depth — position debiasing, signal hierarchy, human judgments for evaluation
- [ ] Designs features across four categories (query, product, interaction, user) with freshness strategy
- [ ] Proposes a four-stage pipeline (query understanding → retrieval → ranking → re-ranking) with clear justification
- [ ] Breaks down latency budget per stage and discusses caching, fallback, and graceful degradation
- [ ] Discusses interleaving, temporal evaluation, and segment-level monitoring
- [ ] Handles edge cases: sponsored results, zero-result queries, tail queries

### Hire

- [ ] Asks some questions but misses sponsored integration or query type diversity
- [ ] Defines offline and online metrics but doesn't discuss position bias
- [ ] Discusses data sources but doesn't go deep on label generation
- [ ] Designs features with some depth but misses cross features or freshness
- [ ] Proposes a multi-stage pipeline but doesn't fully justify each stage
- [ ] Discusses serving at a high level but lacks detailed latency budget
- [ ] Mentions A/B testing but doesn't discuss interleaving or segment-level evaluation

### No Hire

- [ ] Doesn't ask clarifying questions
- [ ] Only mentions CTR as a metric, no discussion of position bias or offline metrics
- [ ] Treats clicks as binary labels without discussing bias
- [ ] Lists basic features without engineering depth
- [ ] Proposes a single-stage model or doesn't discuss pipeline staging
- [ ] No discussion of serving infrastructure or latency
- [ ] No evaluation methodology beyond "A/B test it"

---

## Key Takeaways

1. **Query understanding is the foundation**: A perfect ranker can't fix a misunderstood query. Invest in spell correction, expansion, and intent classification.

2. **Position bias is everywhere**: CTR is not a relevance metric — it's a position-biased engagement metric. Use inverse propensity weighting for training and interleaving for evaluation.

3. **Multi-stage is mandatory at scale**: Retrieval (cheap, broad) → pre-ranking (lightweight filter) → ranking (full model) → re-ranking (business rules). Each stage trades latency for model complexity.

4. **Label quality determines model quality**: Position-debiased clicks, signal hierarchy (purchase > add-to-cart > click > impression), and human judgments for evaluation. Garbage labels → garbage model.

5. **Semantic + lexical retrieval**: BM25 for exact matches, embedding ANN for conceptual matches. Reciprocal Rank Fusion to combine them.

6. **Segment-level evaluation**: Aggregate metrics hide regressions. Report separately for head/tail queries, query types, and product categories.

7. **Cache aggressively**: Head queries are highly cacheable. At 50K QPS, caching can absorb 30%+ of traffic and significantly reduce infrastructure costs.

## Walkthrough

???+ example "Step 1: Requirements"

    E-commerce platform with 500M+ products, 200M MAU, 1B+ search queries/day (12K QPS avg, 50K peak). P99 latency <200ms. Query types: navigational (brand-specific), product (specific intent), attribute (filtered), informational (research). Personalization based on user purchase history and session context. Sponsored results at positions 1, 4, 8. New products appear within 15 minutes. Semantic understanding required beyond BM25.

??? example "Step 2: Metrics"

    **Offline ranking:** NDCG@10, MRR, Precision@K, Recall@K. **Online:** CTR (position-debiased via IPW), add-to-cart rate, purchase rate, search abandonment (<30 %), zero-result rate (<1 %). **Business:** revenue per search, long-tail coverage, seller satisfaction. Position bias addressed via inverse propensity weighting and interleaving experiments. Segment-level evaluation: head vs tail queries, navigational vs product vs informational, new vs returning users.

??? example "Step 3: Data & Features"

    1B queries/day, ~5B click events/day, ~50M purchase events/day. Product catalog: 500M products with title, description, attributes, category, price, reviews, seller rating. **Label generation:** signal hierarchy — purchase > add-to-cart > long dwell (>30s) > click > impression (no click). Position-debiased via IPW. Human judgments on 4-point scale for evaluation. **Query features:** tokens, length, intent (navigational/product/attribute/informational), popularity (log-scaled), predicted category, brand, is_spell_corrected, is_refined. **Product features:** BM25, embedding similarity, rating, review_count, sales_velocity, price_normalized, seller_rating, is_prime, image_quality, product_age. **Cross features:** historical CTR (debiased), category/brand/attribute match, price_match, semantic_similarity. **User features:** purchase_history (category/brand), price_sensitivity, brand_loyalty, session_context, device, location.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[User Query] --> B[Query Understanding<br/>Spell + Expansion + Intent]
        B --> C[BM25<br/>Elasticsearch]
        B --> D[Dense Retrieval<br/>Bi-Encoder ANN]
        C --> E[RRF Merge]
        D --> E
        E --> F[1000 Candidates]
        F --> G[Pre-Ranking<br/>Lightweight GBDT]
        G --> H[200 Candidates]
        H --> I[LambdaMART<br/>2000 trees, 200 features]
        I --> J[Neural Re-Ranker<br/>Top-50 Cross-Encoder]
        J --> K[Re-Ranking<br/>Sponsored + Diversity]
        K --> L[Top 40 Results]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Stage 1 — Query Understanding:** spell correction (edit distance + context-aware), synonym expansion, intent classification (~5ms). **Stage 2 — Retrieval:** BM25 (Elasticsearch, top-500) + dense bi-encoder ANN (E5-Large/BGE-Large, ScaNN 512 shards, top-500). RRF fusion → top-1000 (~20ms). **Stage 3 — Pre-Ranking:** lightweight GBDT on ~50 features; filters to top-200 (~10ms). **Stage 4 — Ranking:** LambdaMART (2000 trees, depth 8, 200+ features). Pairwise loss directly optimizes NDCG via LambdaRank gradient. Fast (~1ms for 200 candidates). Optionally: cross-encoder (BERT-style) on top-50 for semantic precision (~20ms). **Stage 5 — Re-Ranking:** insert sponsored at positions 1/4/8, diversity (multi-brand), freshness boost, business rules (~5ms). Total: ~75ms (within 200ms budget).

??? example "Step 5: Serving & Monitoring"

    Pipeline: query understanding (~5ms) → BM25 (10ms) + ANN (10ms) → RRF fusion (~2ms) → feature assembly from Redis (~5ms) → pre-ranking (~10ms) → LambdaMART scoring (~30ms) → neural re-ranker (~20ms) → re-ranking (~5ms) → total ~75ms p50, ~150ms p99. **Cache:** query results for head queries (15min TTL, ~30 % hit rate), query embeddings (1h, ~50 %), user features (5min, ~80 %), product metadata (1h, ~90 %). **Graceful degradation:** ANN down → BM25 only; ranker down → pre-ranking scores; feature store down → defaults; everything down → raw BM25 results. **Monitoring:** zero-result rate (<1 % alert), search abandonment (<30 %), position-weighted CTR (drop >10 % WoW), long-tail coverage, per-stage latency (p99 >200ms alert), feature freshness, model staleness (>3 days alert). Temporal train/test split. Interleaving for fast ranking comparisons. A/B with gradual rollout and automated rollback.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is position bias a problem for training search ranking models?", "options": ["Position bias doesn&#39;t affect search", "Items in position 1 get clicked more regardless of relevance — using raw clicks as labels teaches the model to reinforce position rather than true relevance", "Position bias only affects ads", "Position bias is too small to matter"], "correct": 1, "explanation": "Position bias means CTR is driven by position, not just relevance. Items in position 1 get clicked more regardless of quality. Using raw clicks as labels creates a feedback loop. Inverse propensity weighting (weight clicks by 1/P(examine position)) debiases training labels."}, {"question": "What is the four-stage pipeline for e-commerce search ranking?", "options": ["BM25 → return results", "Query understanding → retrieval (BM25 + semantic) → pre-ranking (lightweight filter) → ranking (full model) → re-ranking (business rules)", "Single neural model scoring all products", "Random sampling with A/B testing"], "correct": 1, "explanation": "Each stage trades latency for model complexity: query understanding (~5ms, spell correction, intent), retrieval (~20ms, BM25 + ANN → 1000 candidates), pre-ranking (~10ms, lightweight GBDT → 200), ranking (~30ms, LambdaMART), re-ranking (~5ms, sponsored, diversity, business rules). Total ~75ms."}, {"question": "What is Reciprocal Rank Fusion (RRF) and why is it used in search retrieval?", "options": ["A ranking algorithm that replaces BM25", "A method to merge ranked lists from multiple retrieval paths (BM25 + semantic) by combining reciprocal ranks — neither method alone is sufficient", "A caching strategy for search results", "A way to rank products by price"], "correct": 1, "explanation": "RRF merges ranked lists by computing RRF_score(d) = Σ 1/(k + rank_i(d)) for each retrieval path. This combines BM25 (exact keyword matches) and semantic search (conceptual matches) without requiring score normalization between different retrieval methods."}, {"question": "Why should head and tail queries be evaluated separately in search?", "options": ["They shouldn&#39;t — aggregate metrics are sufficient", "Aggregate metrics hide regressions in specific segments — head queries are easy and high-volume, tail queries are harder and often more important for specific user intent", "Tail queries don&#39;t matter for business", "Head queries are the only ones that matter"], "correct": 1, "explanation": "Aggregate NDCG can hide poor performance on tail queries. Head queries (\\\"Nike shoes\\\") are easy and high-volume. Tail queries (\\\"waterproof trail running shoes size 10\") are harder but represent specific purchase intent. Report NDCG separately for each segment to catch regressions."}, {"question": "What is interleaving and why is it faster than A/B testing for search ranking comparison?", "options": ["Interleaving is a type of caching", "Interleaving mixes results from two rankers in the same SERP and measures relative clicks — it converges 10x faster than A/B tests because each user directly compares both rankers", "Interleaving is a preprocessing step", "Interleaving replaces the need for metrics"], "correct": 1, "explanation": "Interleaving presents results from both rankers in a single search page. Users implicitly compare by clicking. Since each user sees both rankers, per-user variance is eliminated, converging 10x faster than A/B tests where each user only sees one ranker."}]'></div>

<div class="flashcard-deck" data-deck-id="45-min-search-ranking" data-cards='[{"front": "Why is position bias a problem for training search ranking models?", "back": "Items in position 1 get clicked more regardless of relevance \u2014 using raw clicks as labels teaches the model to reinforce position rather than true relevance."}, {"front": "What is the four-stage pipeline for e-commerce search ranking?", "back": "Query understanding, retrieval (BM25 + semantic), pre-ranking (lightweight filter), ranking (full model), and re-ranking (business rules)."}, {"front": "What is Reciprocal Rank Fusion (RRF) and why is it used?", "back": "A method to merge ranked lists from multiple retrieval paths (BM25 + semantic) by combining reciprocal ranks \u2014 neither method alone is sufficient."}, {"front": "Why is query understanding important for search ranking?", "back": "The best ranking model cannot fix a misspelled or misunderstood query \u2014 spell correction, query expansion, and intent classification are essential first steps."}, {"front": "How do you generate training labels for search ranking?", "back": "Position-debiased click labels with a signal hierarchy (purchase > add-to-cart > click > impression) and human judgments for evaluation."}, {"front": "What is the latency budget breakdown for a search ranking system at 50K QPS?", "back": "Query understanding (~5ms), retrieval (~20ms), pre-ranking (~10ms), feature assembly (~5ms), ranking (~30ms), re-ranking (~5ms), total around 75ms."}]'></div>
