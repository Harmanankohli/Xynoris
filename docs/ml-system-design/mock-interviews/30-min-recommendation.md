---
title: "30-Min Walkthrough: Movie Recommendation System"
tags:
  - ml-system-design
  - mock-interviews
  - recommendation-systems
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# 30-Min Walkthrough: Movie Recommendation System

A timed, minute-by-minute script simulating a real 30-minute ML system design interview for a movie recommendation system at a streaming platform.

???+ eli5 "🧸 Explain Like I'm 5"
    This walkthrough demonstrates a strong 30-minute recommendation system interview. Recommendation is probably the most commonly asked ML design problem, so seeing how to structure the answer — candidate generation, ranking, cold start, metrics — within 30 minutes is high-leverage preparation for interviews at Netflix, Spotify, Amazon, and most large tech companies.

## Scenario

> **Company**: A streaming platform with 250M+ subscribers and a catalog of 15,000+ titles.
> **Ask**: Design a personalized movie/show recommendation system for the homepage, "Because You Watched" rows, and post-play autoplay.
> **Constraints**: P99 latency < 150ms, implicit feedback (views, watch time, thumbs up/down), cold-start for new users and new titles.

---

## Format Overview

| Phase | Time | Focus |
|-------|------|-------|
| Clarification | 0–3 min | Scope, constraints, assumptions |
| Metrics | 3–8 min | Offline + online metrics, business alignment |
| Data & Features | 8–15 min | Data sources, feature engineering, feature store |
| Model | 15–22 min | Architecture, training, two-stage design |
| Serving | 22–27 min | Online system, latency, caching |
| Evaluation | 27–30 min | A/B testing, monitoring, iteration |

---

## Minute-by-Minute Script

### Phase 1: Problem Clarification (Minutes 0–3)

**Interviewer Prompt**:

> "Design a movie recommendation system for our streaming platform. Users should see personalized recommendations on the homepage, in 'Because You Watched' rows, and as post-play autoplay suggestions."

**Good Candidate Response**:

Before jumping into architecture, let me clarify a few things:

1. **Scale**: You mentioned 250M subscribers — how many daily active users? And the catalog is 15,000 titles?
2. **Feedback signals**: I'm assuming we're primarily working with implicit feedback — watch time, completion rate, thumbs up/down, add-to-list. Is that right, or do we also have star ratings?
3. **Surfaces**: You mentioned three surfaces — homepage rows, "Because You Watched," and post-play autoplay. Do these share the same model or are they separate?
4. **Latency**: What's the latency budget? I'll assume < 150ms at P99 for the recommendation API.
5. **Cold start**: For new users with no watch history, are we relying on popularity-based recommendations, or do we have registration-time signals (genre preferences, etc.)?
6. **Business rules**: Are there editorial slots, franchise promotions, or content-windowing rules that must override the model?

**Average Candidate Response**:

Okay, so we need to recommend movies. I think we should use collaborative filtering — like matrix factorization — to find similar users and recommend what they watched. We could also use deep learning with embeddings.

**What's Wrong**: No clarification questions. Jumps straight to a solution without understanding requirements. Doesn't ask about scale, feedback type, latency, or business constraints.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "We have ~80M DAU. How does that affect your design?" | It means we need a serving system that handles ~50K+ QPS with aggressive caching. Candidate generation must be precomputed or use fast ANN search. |
| "Users can also search — should recommendations influence search?" | They're separate systems but should share user embeddings. Search is intent-driven (user knows what they want); recommendations are discovery-driven. Different models, shared features. |
| "How would you handle a brand-new user who just signed up?" | Multi-signal cold start: popularity-based fallback, genre selection at registration, demographic-based priors, and a contextual bandit that rapidly explores within the first session. |

---

### Phase 2: Metrics (Minutes 3–8)

**Interviewer Prompt**:

> "Good questions. Let's say implicit feedback, all three surfaces share a candidate generation layer with separate re-ranking, and we have editorial overrides. How would you evaluate this system?"

**Good Candidate Response**:

I'd decompose metrics into three layers — model metrics, product metrics, and business metrics — and make sure they're aligned.

**Offline (Model) Metrics**:

| Metric | Purpose |
|--------|---------|
| NDCG@K | Ranking quality — are relevant items near the top? |
| Recall@K | Coverage — do we surface relevant items at all? |
| Hit Rate@10 | Fraction of users with at least one relevant item in top 10 |
| AUC | Binary discrimination — will the user engage or not? |

**Online (Product) Metrics**:

| Metric | Purpose |
|--------|---------|
| Click-through Rate (CTR) | Immediate engagement signal |
| Average Watch Time | Deeper engagement than clicks |
| Session Length | Are users staying on the platform? |
| Browse-to-Play Conversion | Are recommendations driving playback starts? |
| Diversity | Are we showing a variety of genres, or filter bubbles? |

**Business Metrics**:

| Metric | Purpose |
|--------|---------|
| Monthly Retention | Long-term value — the ultimate metric |
| Subscriber Growth | New signups influenced by content discovery |
| Content Utilization | Are we surfacing the long tail, or only popular content? |

**Key Insight**: There are tradeoffs. Optimizing purely for CTR can create filter bubbles and reduce diversity. Optimizing for watch time might push long content over short quality content. I'd set up guardrail metrics — e.g., if diversity drops below a threshold, the experiment fails regardless of CTR gains.

**Average Candidate Response**:

We'd measure accuracy — like how often the user clicks on a recommendation. And maybe precision and recall. We could also look at how long they watch.

**What's Wrong**: Vague, no structure. Doesn't distinguish between offline/online/business metrics. Doesn't discuss tradeoffs or guardrails.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you measure long-term satisfaction vs short-term engagement?" | Retention cohorts: group users by recommendation strategy exposure, measure 30/60/90-day retention. Also track diversity exposure over time. Short-term CTR can be gamed with clickbait thumbnails — retention is harder to game. |
| "What if CTR goes up but retention goes down?" | That's a red flag — it means we're optimizing for clicks that don't translate to value. I'd kill the experiment. It likely means we're surfacing clickbait or novelty items that don't lead to actual viewing. |
| "How do you handle position bias in CTR?" | Use position-aware models or inverse propensity weighting. Items shown in position 1 get clicked more regardless of relevance. Interleaving experiments can also help isolate true preference. |

---

### Phase 3: Data & Features (Minutes 8–15)

**Interviewer Prompt**:

> "Great metric framework. Now let's talk about the data and features you'd use."

**Good Candidate Response**:

**Data Sources**:

| Source | Signals | Freshness |
|--------|---------|-----------|
| Watch History | Title, duration, completion %, timestamps | Real-time (streaming) |
| Explicit Feedback | Thumbs up/down, add-to-list | Real-time |
| Browse Behavior | Impression logs, scroll depth, hover time | Near-real-time |
| User Profile | Age, country, language, device, subscription tier | Daily batch |
| Content Metadata | Genre, cast, director, year, duration, maturity rating | Daily batch |
| Content Embeddings | Plot embeddings from NLP, visual embeddings from thumbnails | Weekly batch |

**Feature Engineering**:

```text
User Features:
  - watch_history_sequence: [title_1, title_2, ...] (last 50 interactions)
  - genre_distribution: vector of genre preferences (exponential decay)
  - avg_session_length: rolling 7-day average
  - completion_rate_by_genre: per-genre engagement signal
  - time_of_day_pattern: when does this user typically watch?

Item Features:
  - popularity_7d: rolling 7-day view count (normalized)
  - avg_completion_rate: how often users finish this title
  - genre_embedding: learned genre representation
  - content_embedding: from plot/description NLP model
  - freshness_days: days since catalog addition

Cross Features:
  - user_genre_affinity: dot product of user genre vector and item genre vector
  - user_similar_items_cf: collaborative filtering score
  - recency_interaction: how recently did user watch similar content?
```

**Feature Store Architecture**:

- **Online store (Redis/DynamoDB)**: Pre-computed user and item features for serving. User features updated on each session. Item features updated hourly.
- **Offline store (Hive/S3)**: Full feature history for training. Includes features that are too expensive to compute online.
- **Streaming pipeline (Kafka + Flink)**: Real-time feature computation — e.g., "number of sci-fi titles watched in the last 24 hours."

**Average Candidate Response**:

We'd use the user's watch history and the movie metadata. Things like genre, cast, and how popular the movie is. We could also use the user's age and location.

**What's Wrong**: Only lists obvious features. No discussion of feature engineering, freshness, cross features, or feature store architecture.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you handle feature drift?" | Monitor feature distributions daily. If the distribution of a feature shifts (e.g., new content genre becomes popular), retrain the model. Use PSI (Population Stability Index) for drift detection. |
| "What's your negative sampling strategy?" | For implicit feedback, we don't have explicit negatives. Sample from: (1) items shown but not clicked, (2) random items from the catalog, (3) popular items the user hasn't watched. Weight these differently — shown-not-clicked is a stronger negative signal than random. |
| "How do you represent the watch sequence?" | Use an RNN/Transformer over the last 50 interactions to produce a dynamic user embedding. Alternatively, use a simpler approach: weighted average of item embeddings with exponential time decay. |

---

### Phase 4: Model Architecture (Minutes 15–22)

**Interviewer Prompt**:

> "Solid feature engineering. Walk me through your model architecture."

**Good Candidate Response**:

I'd use a **two-stage architecture**: candidate generation followed by ranking.

**Stage 1 — Candidate Generation**:

The goal is to narrow 15,000 titles down to ~500 candidates in < 10ms.

| Approach | How It Works | Tradeoffs |
|----------|-------------|-----------|
| Two-Tower Model | User tower and item tower produce embeddings; retrieve via ANN search | Scalable, fast, but limited expressiveness |
| ALS / Matrix Factorization | Factorize the user-item interaction matrix | Simple, well-understood, but cold-start issues |
| Item-Item CF | For each item in user history, find similar items | Good for "Because You Watched" surface |

**My choice**: Two-tower model as the primary candidate generator. It learns user and item embeddings jointly, supports ANN retrieval via FAISS/ScaNN, and can incorporate side features into each tower.

```python
# Two-Tower Architecture (simplified)
class UserTower(nn.Module):
    def __init__(self):
        self.history_encoder = TransformerEncoder(d_model=128, nhead=4, num_layers=2)
        self.demographic_mlp = MLP([64, 128])
        self.output_projection = Linear(128, 128)

    def forward(self, watch_seq, demographics):
        hist_emb = self.history_encoder(watch_seq)  # [batch, 128]
        demo_emb = self.demographic_mlp(demographics)  # [batch, 128]
        combined = hist_emb + demo_emb
        return l2_normalize(self.output_projection(combined))

class ItemTower(nn.Module):
    def __init__(self):
        self.metadata_mlp = MLP([256, 128, 128])
        self.content_encoder = PretrainedContentEncoder(frozen=True)

    def forward(self, metadata, content_emb):
        meta_emb = self.metadata_mlp(metadata)
        combined = meta_emb + content_emb
        return l2_normalize(self.output_projection(combined))

# Training: softmax loss over batch negatives
logits = user_emb @ item_emb.T / temperature
loss = cross_entropy(logits, labels)
```

**Stage 2 — Ranking**:

Score the 500 candidates with a richer model that sees all features.

**Model**: Deep & Cross Network (DCN-v2) or a feature-interaction model like DeepFM. These capture both low-order and high-order feature interactions efficiently.

```text
Input Features (user + item + context, ~200 dimensions)
    → Embedding Layer (categorical features)
    → Cross Network (explicit feature interactions)
    → Deep Network (implicit feature interactions)
    → Output: P(click), P(complete), P(thumbs_up)
    → Multi-objective score = w1*P(click) + w2*P(complete) + w3*P(thumbs_up)
```

**Multi-objective optimization**: Don't just predict clicks — predict engagement depth. Use a weighted combination where weights are tuned by the product team based on business priorities.

**Average Candidate Response**:

I'd use a neural collaborative filtering model. We'd embed users and items, then concatenate the embeddings and pass them through a few fully connected layers to predict whether the user will watch the movie.

**What's Wrong**: Single-stage model (doesn't scale to 15K items at serving time). No distinction between candidate generation and ranking. No discussion of multi-objective optimization.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "Why not just use one big model?" | At 80M DAU and 15K items, scoring all items for every user is too expensive. A single model would need 15K forward passes per request. Two-stage: candidate gen does cheap ANN search (~5ms), ranking model scores only 500 candidates (~20ms). |
| "How do you handle new titles with no interactions?" | Content-based features in the item tower (genre, cast, description embeddings) allow the model to generalize to unseen items. Also use a popularity prior and editorial boosting for new releases. |
| "How do you train the two-tower model?" | Contrastive learning: positive pairs are (user, watched_item), negatives are sampled from the batch. Use in-batch negatives for efficiency. Temperature parameter controls the hardness of the softmax. |

---

### Phase 5: Serving & Infrastructure (Minutes 22–27)

**Interviewer Prompt**:

> "Good architecture. Now let's talk about how this runs in production."

**Good Candidate Response**:

**Serving Pipeline**:

```text
User Request
  → API Gateway (auth, rate limiting)
  → Recommendation Service
    → Feature Store (Redis): fetch user features (~5ms)
    → Candidate Generation: ANN search over item embeddings (~5ms)
    → Feature Assembly: join candidate features with user/context features (~3ms)
    → Ranking Model Inference: score 500 candidates (~15ms)
    → Post-Processing: business rules, diversity, editorial overrides (~2ms)
  → Return Top 20 Recommendations
Total: ~30ms (well within 150ms budget)
```

**Key Design Decisions**:

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **ANN Index** | FAISS with IVF-PQ | Sub-millisecond search over 15K items; IVF partitioning for speed, PQ for memory efficiency |
| **Feature Store** | Redis Cluster | Low-latency reads, high availability, supports TTL for feature freshness |
| **Model Serving** | Triton Inference Server | Supports batching, multi-model serving, GPU inference |
| **Caching** | Two-layer: CDN (static) + Redis (personalized) | Cache popular-user recommendations (top 20% of users = 80% of traffic) |
| **Fallback** | Popularity-based recommendations | If model service is down, return trending titles |

**Real-time Updates**:

- User features update on each interaction via Kafka → Flink → Redis
- Item embeddings recomputed nightly via batch pipeline (Spark)
- User embeddings updated incrementally: online learning with a small learning rate on recent interactions

**Average Candidate Response**:

We'd deploy the model using TensorFlow Serving and put a Redis cache in front of it. If the cache misses, we run the model. We'd also have a load balancer.

**What's Wrong**: No latency budget breakdown. Doesn't discuss ANN search, feature assembly, or fallback mechanisms. Treats serving as just "deploy model."

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "What happens if the model service goes down?" | Graceful degradation: (1) serve cached recommendations, (2) fall back to a popularity-based model that's computed hourly and stored in Redis, (3) if Redis is also down, return a pre-computed static list. The user should never see an empty page. |
| "How do you update embeddings in real-time?" | For item embeddings, batch retraining is fine (items don't change often). For user embeddings, use an approximate online update: re-encode the user's recent interactions and blend with the cached embedding using exponential moving average. |
| "How do you handle cache invalidation?" | User recommendation cache has a TTL of ~1 hour. Invalidate on significant events (user finishes a show, adds to list). For the top 1% of users, use event-driven invalidation. |

---

### Phase 6: Evaluation & Monitoring (Minutes 27–30)

**Interviewer Prompt**:

> "Almost out of time. How would you evaluate this system and monitor it in production?"

**Good Candidate Response**:

**Offline Evaluation**:

- **Held-out test set**: Split data temporally — train on interactions up to day T, test on day T+1 to T+7. Never use random splits (leaks future information).
- **Replay evaluation**: Simulate what the model would have recommended given historical context, compare against what users actually interacted with.
- **Human evaluation**: For a sample of recommendations, have human raters judge relevance. Expensive but catches cases where offline metrics are misleading.

**Online Evaluation**:

- **A/B testing**: Roll out new models to 5% of traffic first. Monitor primary metrics (CTR, watch time, retention) and guardrail metrics (diversity, content utilization).
- **Interleaving**: For faster convergence, mix results from two models in the same session and measure relative engagement.
- **Gradual rollout**: 5% → 20% → 50% → 100% over 2-4 weeks, with automated rollback if guardrail metrics degrade.

**Production Monitoring**:

| Monitor | What to Track | Alert Threshold |
|---------|---------------|-----------------|
| Feature drift | PSI of key feature distributions | PSI > 0.2 for any feature |
| Model staleness | Days since last retraining | > 7 days |
| Prediction distribution | Distribution of predicted scores | Significant shift from baseline |
| Latency | P50, P95, P99 of recommendation API | P99 > 150ms |
| Business metrics | Daily CTR, watch time, retention | > 5% drop from baseline |

**Average Candidate Response**:

We'd run A/B tests to compare the new model against the old one. If the new model has better CTR, we roll it out. We'd also set up dashboards to monitor accuracy.

**What's Wrong**: Only A/B testing, no offline evaluation. No discussion of guardrail metrics, gradual rollout, or monitoring for drift.

---

## Common Mistakes

1. **Jumping to solutions without clarifying requirements**: The best candidates ask 5-6 questions before touching architecture. This shows maturity and prevents building the wrong system.

2. **Proposing a single model**: A monolithic model that scores all 15K items for every user won't meet latency requirements. Two-stage (candidate gen + ranking) is the standard.

3. **Ignoring the feature store**: Features need to be served with low latency. Not discussing the feature store architecture (Redis, DynamoDB) is a red flag.

4. **Only optimizing for clicks**: CTR is easy to measure but doesn't capture engagement depth. A user who clicks and abandons in 10 seconds is worse than one who watches for 30 minutes.

5. **Not discussing cold start**: New users and new titles are a real problem. Proposing "we'll use collaborative filtering" without a cold-start strategy shows lack of production thinking.

6. **Forgetting business rules**: Real systems have editorial overrides, franchise promotions, and content-windowing rules. A model-only solution ignores these.

7. **No latency budget breakdown**: Saying "we'll use a cache" isn't enough. Strong candidates break down the latency into each component and show the total fits within the budget.

8. **Random train/test split**: For temporal data, random splits leak future information. Always use temporal splits.

9. **Ignoring diversity**: Optimizing for a single metric creates filter bubbles. Strong candidates discuss diversity, exploration, and guardrail metrics.

10. **No monitoring plan**: A model without monitoring will silently degrade. Discuss feature drift, model staleness, and automated alerts.

---

## Scoring Rubric

### Strong Hire

- [ ] Asks precise clarifying questions about scale, feedback type, latency, and business constraints before designing
- [ ] Defines a complete metric hierarchy (offline → online → business) with guardrails and tradeoff discussion
- [ ] Designs a feature engineering strategy with cross features, real-time features, and feature store architecture
- [ ] Proposes a two-stage model (candidate gen + ranking) with clear justification for each component
- [ ] Breaks down serving latency by component and discusses caching, fallback, and graceful degradation
- [ ] Discusses temporal train/test splits, interleaving experiments, and gradual rollout
- [ ] Demonstrates awareness of production concerns: drift monitoring, model staleness, and automated rollback
- [ ] Communicates clearly, uses appropriate depth for the time constraint, and drives the conversation

### Hire

- [ ] Asks some clarifying questions but misses a key constraint
- [ ] Defines offline and online metrics but doesn't discuss tradeoffs or guardrails
- [ ] Discusses features with some engineering depth but misses real-time features or cross features
- [ ] Proposes a reasonable model architecture but doesn't fully justify staging or multi-objective design
- [ ] Discusses serving at a high level but lacks latency breakdown or fallback strategy
- [ ] Mentions A/B testing but doesn't discuss rollout strategy or monitoring depth
- [ ] Shows solid understanding of ML system design fundamentals with minor gaps

### No Hire

- [ ] Jumps to a solution without asking any clarifying questions
- [ ] Only mentions accuracy or a single metric with no discussion of business alignment
- [ ] Lists features without any engineering discussion (no freshness, no cross features, no store)
- [ ] Proposes a single model that wouldn't meet latency requirements at scale
- [ ] Doesn't discuss serving infrastructure, caching, or latency
- [ ] No discussion of evaluation methodology or monitoring
- [ ] Shows fundamental gaps in ML system design thinking

---

## Key Takeaways

1. **Clarify first, design second**: Spending 2-3 minutes on clarifying questions prevents building the wrong system and shows maturity.

2. **Two-stage is the standard**: Candidate generation (fast, coarse) + ranking (slow, precise) is the pattern for any recommendation system at scale.

3. **Metrics are layered**: Offline metrics validate the model, online metrics validate the product, and business metrics validate the strategy. Don't skip layers.

4. **Features are half the battle**: Feature engineering, freshness, and the feature store architecture often matter more than the model choice.

5. **Latency is a budget, not a constraint**: Break down the 150ms into components (feature lookup, ANN search, model inference, post-processing) and ensure each fits.

6. **Plan for failure**: Graceful degradation (cached results → popularity fallback → static list) ensures users always see recommendations.

7. **Monitor everything**: Feature drift, model staleness, prediction distribution, and business metrics all need automated monitoring and alerts.

## Walkthrough

???+ example "Step 1: Requirements"

    Streaming platform with 250M+ subscribers, 15K+ titles, 80M DAU (~50K+ QPS). P99 latency <150ms. Three surfaces: homepage rows, "Because You Watched," post-play autoplay. Implicit feedback only (watch time, completion rate, thumbs, add-to-list). Cold start for new users (no watch history) and new titles (no interactions). Editorial overrides and franchise promotions must be supported. Multi-objective: engagement depth, not just clicks.

??? example "Step 2: Metrics"

    **Offline:** NDCG@K, Recall@K, Hit Rate@10, AUC. **Online:** CTR, average watch time, session length, browse-to-play conversion, diversity (intra-list distance, category spread). **Business:** monthly retention, subscriber growth, content utilization (long-tail surfacing). Guardrail: if diversity drops below threshold, experiment fails regardless of CTR. Key insight: retention cohorts (30/60/90-day) measure long-term satisfaction; short-term CTR can be gamed by clickbait.

??? example "Step 3: Data & Features"

    **Sources:** watch history (title, duration, completion %, timestamps), explicit feedback (thumbs, add-to-list), browse behavior (impressions, scroll depth), user profile (age, country, device, tier), content metadata (genre, cast, director, year, duration), content embeddings (plot NLP + thumbnail visual). **User features:** watch_history_sequence (last 50), genre_distribution (exponential decay), avg_session_length (7d rolling), completion_rate_by_genre, time_of_day_pattern. **Item features:** popularity_7d, avg_completion_rate, genre_embedding, content_embedding, freshness_days. **Cross features:** user_genre_affinity (dot product), user_similar_items_cf, recency_interaction.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[User] --> B[Two-Tower<br/>Candidate Generation]
        B --> C[ANN Search<br/>FAISS IVF-PQ]
        C --> D[500 Candidates]
        D --> E[DCN-V2<br/>Multi-Objective Ranker]
        E --> F[Re-Ranking<br/>Diversity + Business Rules]
        F --> G[Top 20 Recommendations]
        H[User Features] --> E
        I[Item Features] --> B
        I --> E

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Stage 1 — Candidate Generation:** Two-tower model. User tower: TransformerEncoder (2-layer, d=128) over watch sequence + demographic MLP. Item tower: metadata MLP + content encoder. Trained with softmax loss (in-batch negatives) and temperature scaling. ANN retrieval via FAISS IVF-PQ over 15K items (~5ms). **Stage 2 — Ranking:** DCN-V2 with multi-task heads (P(click), P(complete), P(thumbs_up)). Cross network + deep MLP. Multi-objective score = w1·P(click) + w2·P(complete) + w3·P(thumbs_up). Weights tuned via A/B. **Stage 3 — Re-ranking:** diversity injection, editorial overrides, freshness boost. Total ~30ms.

??? example "Step 5: Serving & Monitoring"

    Pipeline: API gateway → feature store (Redis, ~5ms) → ANN candidate gen (~5ms) → feature assembly (~3ms) → DCN-V2 ONNX inference (~15ms) → post-processing (~2ms) → total ~30ms (within 150ms budget). **Caching:** two-layer — CDN for static assets, Redis for popular-user recommendations (top 20 % users = 80 % traffic). **Fallback:** popularity-based recommendations (computed hourly, stored in Redis) if model service down. **Infrastructure:** FAISS IVF-PQ index, Redis cluster, Triton Inference Server for model serving. **Monitoring:** feature drift (PSI >0.2), model staleness (>7 days alert), prediction distribution shifts, latency (p99 >150ms). Temporal train/test split. Gradual rollout: 5 % → 20 % → 50 % → 100 % with automated rollback.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the two-stage architecture for movie recommendations and why is it necessary?", "options": ["Single model scoring all 15K titles", "Candidate generation (fast ANN search, ~5ms) narrows 15K to ~500, then ranking (rich model, ~15ms) scores the 500 — a single model scoring all items per user is too expensive", "Pre-compute all recommendations offline", "Use only collaborative filtering"], "correct": 1, "explanation": "At 80M DAU and 15K items, scoring all items for every request requires 15K forward passes — too expensive for real-time. Two-stage: cheap candidate gen via ANN search (~5ms), then expensive ranking on 500 candidates (~15ms). This is the standard pattern for recommendation at scale."}, {"question": "What is a two-tower model for candidate generation?", "options": ["A model with two separate databases", "User tower and item tower produce embeddings independently; retrieval is done via ANN search over pre-computed item embeddings", "A model that processes two types of data sequentially", "A model with two output heads"], "correct": 1, "explanation": "Two-tower models learn user and item embeddings jointly. At serving time, the user tower encodes the user, and ANN search finds the nearest item embeddings. This supports sub-millisecond retrieval over millions of items because item embeddings are pre-computed."}, {"question": "Why should recommendation systems use temporal train/test splits instead of random splits?", "options": ["Temporal splits are faster", "Random splits leak future information — the model sees items the user will watch next week during training, producing overly optimistic results", "Temporal splits require less data", "Random splits always produce worse models"], "correct": 1, "explanation": "For temporal data, random splits let the model see future interactions during training. A user watches movie A on day 1 and movie B on day 7 — a random split might put B in training and A in test, letting the model \\\"cheat\\\" by knowing the future. Temporal splits (train on weeks 1-3, test on week 4) prevent this."}, {"question": "What is the graceful degradation strategy when the recommendation model service is down?", "options": ["Return an error to the user", "Serve cached recommendations → fall back to popularity-based model computed hourly → return pre-computed static list", "Wait for the service to recover", "Show random items"], "correct": 1, "explanation": "Graceful degradation ensures users always see recommendations: (1) serve cached recommendations (~60% hit rate), (2) fall back to popularity-based model stored in Redis, (3) if Redis is also down, return a pre-computed static list. The user should never see an empty page."}, {"question": "What guardrail metric should kill an experiment even if CTR improves?", "options": ["None — CTR is always the primary metric", "Diversity dropping below a threshold — filter bubbles reduce long-term retention even when short-term CTR increases", "Server latency increasing", "Number of recommendations served"], "correct": 1, "explanation": "Diversity is a critical guardrail. An experiment that improves CTR by showing only popular content creates filter bubbles that harm long-term retention. If the Herfindahl index of content categories drops below a threshold, the experiment fails regardless of CTR gains."}]'></div>

<div class="flashcard-deck" data-deck-id="30-min-recommendation" data-cards='[{"front": "What is the two-stage architecture for movie recommendations and why is it necessary?", "back": "Candidate generation (fast ANN search narrowing 15K to 500) followed by ranking (rich model scoring 500 candidates) \u2014 a single model scoring all items per user is too expensive."}, {"front": "What is a two-tower model for candidate generation?", "back": "User tower and item tower produce embeddings independently; retrieval is done via ANN search over pre-computed item embeddings."}, {"front": "Why should recommendation systems use temporal train/test splits instead of random splits?", "back": "Random splits leak future information \u2014 the model sees items the user will watch next week during training, producing overly optimistic results."}, {"front": "What metrics should be tracked for a recommendation system?", "back": "Offline: NDCG@K, Recall@K. Online: CTR, watch time, session length, diversity. Business: retention, subscriber growth, content utilization."}, {"front": "How do you handle the cold-start problem for new users?", "back": "Popularity-based fallback, genre selection at registration, demographic-based priors, and contextual bandits for rapid exploration in the first session."}, {"front": "What are the key serving components for a recommendation system at scale?", "back": "ANN index (FAISS) for fast candidate retrieval, Redis feature store for low-latency feature reads, Triton for model inference, and multi-layer caching."}]'></div>
