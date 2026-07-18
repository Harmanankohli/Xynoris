---
title: "30-Min Walkthrough: Social Media Feed Ranking"
tags:
  - ml-system-design
  - mock-interviews
  - feed-ranking
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# 30-Min Walkthrough: Social Media Feed Ranking

A timed, minute-by-minute script simulating a real 30-minute ML system design interview for a social media feed ranking system.

???+ eli5 "🧸 Explain Like I'm 5"
    This walkthrough shows you exactly what a strong 30-minute ML design interview looks like, minute by minute — what to say, how much detail to go into, and when to move on. Feed ranking is a good practice problem because it touches every important area: clarifying requirements, defining metrics, feature engineering, model choice, and serving latency — all within a tight time box.

## Scenario

> **Company**: A social media platform with 500M+ monthly active users and 100M+ daily active users creating and consuming content (posts, stories, reels, links).
> **Ask**: Design a feed ranking system that shows users the most relevant and engaging content from people they follow, with a "Suggested For You" discovery section.
> **Constraints**: P99 latency < 100ms, must balance engagement with user well-being, handle diverse content types, and manage a real-time content stream.

---

## Format Overview

| Phase | Time | Focus |
|-------|------|-------|
| Clarification | 0–3 min | Content types, surfaces, engagement vs well-being balance |
| Metrics | 3–8 min | Engagement metrics, creator metrics, well-being guardrails |
| Data & Features | 8–15 min | User, content, interaction features; real-time signals |
| Model | 15–22 min | Multi-objective ranking, candidate generation, content understanding |
| Serving | 22–27 min | Real-time feed assembly, caching, freshness |
| Evaluation | 27–30 min | A/B testing, long-term metrics, well-being monitoring |

---

## Minute-by-Minute Script

### Phase 1: Problem Clarification (Minutes 0–3)

**Interviewer Prompt**:

> "Design a feed ranking system for our social media platform. Users should see the most relevant posts from people they follow, plus a 'Suggested For You' section for discovering new content."

**Good Candidate Response**:

Let me clarify a few things:

1. **Content types**: Are we ranking a mix of text posts, images, videos/reels, links, and stories? Or is this just the main feed? Different content types have different engagement patterns.

2. **Surfaces**: Just the main feed, or also notifications, stories tray, and explore page? I'll assume main feed + suggested for now.

3. **Ranking vs chronological**: Do we need a chronological option for users who prefer it? How do we handle users who switch between ranked and chronological?

4. **Engagement vs well-being**: Social media ranking has a tension between maximizing engagement and user well-being. Are there guardrails against doomscrolling, misinformation, or outrage content?

5. **Creator ecosystem**: Do we need to consider creator distribution? E.g., ensuring new creators get some visibility, not just mega-influencers.

6. **Real-time**: How quickly should new posts from followed accounts appear? Within seconds, or is minutes acceptable?

7. **Scale**: 100M DAU, each opening the feed ~10 times/day = ~1B feed requests/day. ~12K QPS average, ~50K peak?

**Average Candidate Response**:

We need to rank posts in the user's feed. I'd use a model that predicts which posts the user will engage with — click, like, comment — and show the highest-scoring ones first.

**What's Wrong**: Doesn't ask about content types, well-being, or creator ecosystem. Single-objective (engagement) without considering other objectives.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you balance engagement and well-being?" | Multi-objective optimization: don't just maximize clicks. Include negative signals (hide, report, "see less") as objectives to minimize. Add well-being guardrails: limit consecutive negative-content posts, cap session length recommendations, and promote diverse viewpoints. |
| "New creators complain they get no distribution." | This is the "rich get richer" problem. Solutions: (1) exploration budget — reserve 10-20% of feed slots for content from creators the user doesn't follow, (2) new creator boost — slightly uprank content from creators with < 1000 followers, (3) quality-based distribution — rank on predicted quality, not follower count. |
| "Posts should appear within 30 seconds of creation." | This means we need a near-real-time content ingestion pipeline. New posts enter a candidate pool immediately, and the user's feed is re-scored on each request (not pre-computed). |

---

### Phase 2: Metrics (Minutes 3–8)

**Interviewer Prompt**:

> "Good questions. Assume mixed content types, ranked feed with suggested section, engagement with well-being guardrails, 30-second freshness, and 50K peak QPS. Set up metrics."

**Good Candidate Response**:

I'd organize metrics into four categories with explicit tradeoff management.

**Engagement Metrics**:

| Metric | What It Measures | Signal Strength |
|--------|-----------------|-----------------|
| **Impressions** | Content shown to users | Weak (just displayed) |
| **Click-through Rate** | User taps/views content | Medium (engagement intent) |
| **Like Rate** | User likes content | Strong (positive signal) |
| **Comment Rate** | User comments | Very strong (deep engagement) |
| **Share Rate** | User shares content | Strongest (viral signal) |
| **Dwell Time** | Time spent on content | Strong (attention signal) |
| **Session Length** | Total time on platform | Mixed (can indicate addiction) |

**Negative Signal Metrics** (critical for well-being):

| Metric | What It Measures | Why It Matters |
|--------|-----------------|----------------|
| **Hide Rate** | User hides a post | Content is unwanted |
| **Report Rate** | User reports content | Content is harmful |
| **"See Less" Rate** | User asks to see less of this type | Preference signal |
| **Scroll-past Rate** | Content shown but user scrolls past | Low relevance |
| **Unfollow Rate** | User unfollows after seeing content | Negative association |

**Creator Metrics**:

| Metric | What It Measures |
|--------|-----------------|
| **Creator Reach** | % of followers who see a creator's posts |
| **New Creator Visibility** | Impressions for creators with < 1K followers |
| **Content Diversity** | Distribution of content types in feed |
| **Creator Retention** | Are creators staying active? |

**Well-being Guardrail Metrics**:

| Metric | What It Measures | Threshold |
|--------|-----------------|-----------|
| **Consecutive negative content** | Max streak of negative-impact posts | < 3 in a row |
| **Viewpoint diversity** | Are we showing diverse perspectives? | Measured weekly |
| **Session recaps** | Do users feel good after browsing? | Survey-based |
| **Time limit nudges** | Are we encouraging healthy usage? | Track engagement with nudges |

**Key Insight**: Engagement and well-being can conflict. A post that maximizes CTR (outrage bait) may increase hide/report rates. The ranking model needs to optimize a **weighted multi-objective score** where negative signals actively penalize the ranking, not just get ignored.

**Average Candidate Response**:

We'd measure CTR, likes, comments, and shares. We want to maximize engagement — more time spent on the platform means the ranking is working.

**What's Wrong**: Only positive engagement signals. No negative signals or well-being metrics. No discussion of the tension between engagement and user well-being.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you weight these different signals?" | Multi-objective scoring: score = w1*P(like) + w2*P(comment) + w3*P(share) + w4*P(dwell>30s) - w5*P(hide) - w6*P(report). Weights are tuned via A/B tests with long-term retention as the ultimate metric, not short-term engagement. |
| "What if maximizing CTR leads to more doomscrolling?" | That's why session length alone isn't a good metric. Track "positive session rate" — did the user feel good after browsing? Use surveys and the "your activity" dashboard to measure self-reported well-being. Add nudge mechanisms for long sessions. |
| "How do you measure content diversity?" | Compute the Herfindahl index of content categories, creator follower counts, and political/viewpoint diversity in each user's feed. If the index drops below a threshold (too concentrated), inject diversity through exploration. |

---

### Phase 3: Data & Features (Minutes 8–15)

**Interviewer Prompt**:

> "Good metric framework. Now let's talk about data and features."

**Good Candidate Response**:

**Data Sources**:

| Source | Signals | Freshness |
|--------|---------|-----------|
| Content stream | Post text, images, video, links, hashtags, mentions | Real-time |
| User actions | Likes, comments, shares, hides, reports, follows, unfollows | Real-time |
| User profile | Demographics, interests, follow graph, join date | Daily batch |
| Creator profile | Follower count, posting frequency, engagement rate | Daily batch |
| Session context | Time of day, device, session depth, previous interactions | Per-session |

**Feature Categories**:

**1. User Features**:
```text
- user_id_embedding: learned user representation (128-d)
- follower_count: social graph size
- interest_categories: top-N interest categories from engagement history
- activity_level: posts/week, comments/week
- session_patterns: typical session length, time of day
- content_preferences: engagement rates by content type (text, image, video)
- negative_signal_rate: historical hide/report rate
```

**2. Content Features**:
```text
- content_type: text / image / video / link / story
- content_embedding: multimodal embedding (text + image)
- creator_embedding: learned creator representation
- creator_follower_count: popularity signal
- content_age: seconds since creation
- engagement_rate: likes/impressions (if available)
- has_media: boolean for image/video
- text_length: character count
- has_link: boolean for external links
- sentiment_score: NLP-derived sentiment
- toxicity_score: content moderation score
```

**3. Interaction Features**:
```text
- user_creator_affinity: historical engagement with this creator
- user_content_similarity: embedding similarity between user interests and content
- social_proof: how many of user's friends engaged with this content
- recency_decay: exponential decay based on content age
- position_in_session: where in the feed (early vs deep scroll)
```

**4. Context Features**:
```text
- time_of_day: morning/afternoon/evening/night
- day_of_week: weekday vs weekend
- device_type: mobile vs desktop
- network_type: wifi vs cellular (affects video loading)
- session_depth: how many posts already seen in this session
```

**Feature Engineering — Real-time Aggregation**:

```text
Streaming Pipeline (Kafka → Flink):
  - user_engagement_rate_1h: rolling engagement rate in last hour
  - user_content_type_preference: real-time content type preferences
  - trending_content: content with rapidly increasing engagement
  - creator_velocity: engagement growth rate for a creator's recent posts
```

**Average Candidate Response**:

We'd use features like the user's past engagement with the creator, the content type, and how old the post is. We'd also look at how many likes and comments the post already has.

**What's Wrong**: Only basic features. No embedding features, no real-time aggregation, no negative signal features, no context features.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you handle the cold-start problem for new users?" | For new users: (1) use demographic-based priors, (2) show popular content initially, (3) use the first few interactions to rapidly update the user embedding via online learning, (4) leverage the follow graph — if they follow someone, use that person's interests as a proxy. |
| "How do you prevent popularity bias?" | Content features like creator_follower_count can dominate. Solutions: (1) don't include raw follower count — use engagement rate instead, (2) use inverse propensity weighting for popular content, (3) reserve exploration slots for long-tail content. |
| "What about social proof features?" | "5 of your friends liked this" is a powerful signal. Compute this as: for each candidate post, count the number of the user's followees who engaged. This is expensive to compute in real-time — pre-compute for trending content, use approximate counts for the rest. |

---

### Phase 4: Model Architecture (Minutes 15–22)

**Interviewer Prompt**:

> "Solid features. Walk me through the model architecture."

**Good Candidate Response**:

I'd use a **multi-stage, multi-objective architecture**.

**Stage 1: Candidate Generation** (~2000 candidates → ~500)

Three candidate sources, then merge:

| Source | What It Captures | Candidates |
|--------|-----------------|------------|
| **Followee content** | Posts from people the user follows | ~300 |
| **Social graph expansion** | Posts engaged by followees (friends-of-friends) | ~100 |
| **Interest-based discovery** | Content matching user interests (no follow relationship) | ~100 |

For followee content: pre-compute a candidate pool per user, updated on each followee's new post. Use a lightweight model to filter low-quality content before ranking.

**Stage 2: Lightweight Ranking** (~500 → ~200)

Fast model (logistic regression or small GBDT) to filter obviously irrelevant content:
- Score on ~50 features
- Eliminate bottom 60%
- Purpose: reduce the candidate set for the expensive ranking model

**Stage 3: Multi-Objective Ranking** (~200 candidates scored)

**Model**: Deep neural network with multi-task learning.

```text
Input: ~200 features (user + content + interaction + context)
  → Shared layers: 3 hidden layers (512, 256, 128)
  → Task-specific heads:
      Head 1: P(click)
      Head 2: P(like)
      Head 3: P(comment)
      Head 4: P(share)
      Head 5: P(dwell > 30s)
      Head 6: P(hide)
      Head 7: P(report)

Multi-objective score:
  S = w1*P(click) + w2*P(like) + w3*P(comment) + w4*P(share) + w5*P(long_dwell)
    - w6*P(hide) - w7*P(report)
```

**Why multi-task?**
- Shared backbone learns general user-content relevance
- Task-specific heads capture different engagement signals
- Negative heads (hide, report) actively penalize harmful content
- Weights (w1-w7) are tuned via A/B tests

**Stage 4: Re-ranking & Business Logic** (~200 → final feed of ~50)

| Rule | Purpose |
|------|---------|
| **Diversity injection** | No more than 3 consecutive posts from the same creator |
| **Content type diversity** | Mix text, image, video, link |
| **Exploration slots** | Reserve 10% for content from non-followed creators |
| **New creator boost** | Slight uprank for creators with < 1K followers |
| **Well-being guardrail** | No more than 2 consecutive negative-impact posts |
| **Ad insertion** | Insert sponsored content at positions 3, 8, 15 |
| **Freshness boost** | Slight uprank for posts < 1 hour old |

**Average Candidate Response**:

I'd use a deep learning model that takes in user features and post features, and predicts whether the user will engage. We'd train it on historical engagement data and rank posts by predicted engagement.

**What's Wrong**: Single objective (engagement), no multi-task learning, no negative signals, no re-ranking with diversity and well-being rules.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "Why not just optimize for engagement?" | Pure engagement optimization creates filter bubbles, promotes outrage content, and leads to user burnout. Users who feel bad after browsing will churn. Multi-objective with negative signals ensures we optimize for positive engagement, not just any engagement. |
| "How do you handle the explore vs exploit tradeoff?" | 90% exploitation (best predicted engagement) + 10% exploration (new content, new creators, diverse topics). Exploration prevents filter bubbles and helps new creators get discovered. Use contextual bandits for smarter exploration. |
| "How do you prevent the feed from becoming stale?" | Content freshness decay: older content gets exponentially downranked. Also, if a user has seen all new content, expand the candidate pool to include content from 2nd-degree connections and interest-based recommendations. |

---

### Phase 5: Serving (Minutes 22–27)

**Interviewer Prompt**:

> "Good architecture. How does this serve 50K QPS with 30-second freshness?"

**Good Candidate Response**:

**Feed Assembly Pipeline**:

```text
User Opens App
  → Feed Service
    → Fetch Pre-computed Candidates (~5ms)
      - User's followee content pool (pre-computed, updated on new posts)
      - Interest-based candidates (pre-computed hourly)
      - Social proof candidates (pre-computed)
    → Fetch Real-time Features (~5ms)
      - User features from Redis
      - Content features from Redis
      - Session context from request
    → Lightweight Ranking (~5ms)
      - Fast model: filter 500 → 200
    → Full Ranking (~15ms)
      - Multi-objective model: score 200 candidates
    → Re-ranking (~3ms)
      - Diversity, freshness, exploration, ad insertion
    → Response: top 50 posts with metadata
Total: ~33ms (well within 100ms budget)
```

**Candidate Pre-computation**:
- **Followee pool**: Updated in real-time via Kafka when a followee creates a new post. Each user's candidate pool stored in Redis.
- **Interest pool**: Computed hourly via batch pipeline. Top 1000 posts matching user interests.
- **Social proof**: Updated every 15 minutes. Posts with high friend engagement.

**Caching**:

| Cache | What | Hit Rate | TTL |
|-------|------|----------|-----|
| Pre-ranked feed | Top 50 posts for active users | ~60% | 5 min |
| User features | User profile and behavior features | ~90% | 15 min |
| Content features | Post metadata and engagement stats | ~80% | 5 min |
| Social proof | Friend engagement counts | ~70% | 15 min |

**Freshness vs Performance**:
- Pre-computed candidates ensure low latency
- Real-time feature fetch ensures freshness
- Cache TTL of 5 minutes balances freshness with performance
- For users who scroll deep (> 50 posts), compute additional candidates on-demand

**Average Candidate Response**:

We'd pre-compute the feed for each user and cache it. When the user opens the app, we serve the cached feed. We'd refresh the cache every few minutes.

**What's Wrong**: Fully pre-computed feeds can't incorporate real-time signals. No discussion of how to handle deep scrolling or freshness.

**Interviewer Follow-ups**:

| Question | Suggested Response |
|----------|--------------------|
| "How do you handle a user who scrolls past the first 50 posts?" | Pagination: the first 50 are pre-ranked and cached. For subsequent pages, compute on-demand using the same pipeline with a larger candidate pool. Cache the expanded feed with a shorter TTL (1 min). |
| "What about notification-triggered refreshes?" | When a high-priority event happens (close friend posts, trending content), push a notification and invalidate the user's feed cache. Next time they open the app, they get fresh content. |
| "How do you handle the 'stale feed' problem?" | Three mechanisms: (1) 5-minute cache TTL, (2) real-time candidate injection (new posts from close friends bypass the cache), (3) session-depth-based diversity (show more exploration content as the user scrolls deeper). |

---

### Phase 6: Evaluation & Monitoring (Minutes 27–30)

**Interviewer Prompt**:

> "Almost out of time. How would you evaluate this system?"

**Good Candidate Response**:

**Offline Evaluation**:
- **Temporal split**: Train on weeks 1-3, test on week 4
- **Multi-objective metrics**: Evaluate each head separately (P(click), P(like), etc.) and the combined score
- **Position-debiased evaluation**: Use inverse propensity weighting for click-based labels

**Online Evaluation**:
- **A/B testing**: 5% → 20% → 50% → 100% rollout
- **Primary metrics**: Daily active users, session length, content interactions
- **Guardrail metrics**: Hide rate, report rate, unfollow rate, user satisfaction surveys
- **Long-term holdout**: 1% of users see the old ranking for 30+ days to measure retention impact

**Production Monitoring**:

| Monitor | What to Track | Alert Threshold |
|---------|---------------|-----------------|
| Engagement rates | CTR, like rate, comment rate, share rate | > 10% drop week-over-week |
| Negative signals | Hide rate, report rate | > 20% increase |
| Feed diversity | Content type distribution, creator concentration | Significant shift |
| New creator reach | Impressions for new creators | Drop > 20% |
| Latency | P50, P95, P99 | P99 > 100ms |
| Well-being signals | Session length distribution, time-limit nudge engagement | Significant shift |

**Average Candidate Response**:

We'd run A/B tests and measure CTR. If CTR goes up, the new model is better. We'd also track daily active users.

**What's Wrong**: Only CTR. No guardrail metrics, no long-term retention measurement, no well-being monitoring.

---

## Common Mistakes

1. **Only optimizing for engagement**: Pure engagement maximization creates filter bubbles, promotes outrage, and leads to user churn. Multi-objective with negative signals is essential.

2. **Ignoring negative signals**: Hides, reports, and unfollows are critical signals. A post with high CTR but high hide rate is harmful, not engaging.

3. **No diversity mechanism**: Without diversity rules, the feed becomes repetitive (same creators, same content types). Users get bored and churn.

4. **Ignoring the creator ecosystem**: If only mega-influencers get distribution, new creators leave the platform. Exploration slots and new creator boosts are essential.

5. **Pre-computing the entire feed**: Fully pre-computed feeds can't incorporate real-time signals (trending content, friend engagement). Hybrid approach: pre-compute candidates, rank in real-time.

6. **No well-being guardrails**: Social media ranking has ethical implications. Limit consecutive negative content, encourage diverse viewpoints, and support time-limit nudges.

7. **No freshness mechanism**: Stale feeds (showing content from hours ago) frustrate users. Freshness decay and real-time candidate injection keep the feed current.

8. **Position bias in training data**: Users engage more with top-positioned content. De-bias training labels to avoid reinforcing position bias.

9. **No exploration**: Without exploration, the model creates a feedback loop — it only shows what users have engaged with before, preventing discovery.

10. **Short-term optimization**: Optimizing for immediate engagement (CTR) can harm long-term retention. Measure 30-day retention as the ultimate metric.

---

## Scoring Rubric

### Strong Hire

- [ ] Asks about content types, well-being tradeoffs, creator ecosystem, and freshness requirements
- [ ] Defines a complete metric framework with engagement, negative signals, creator metrics, and well-being guardrails
- [ ] Designs features across user, content, interaction, and context with real-time aggregation
- [ ] Proposes multi-objective multi-task model with negative signal heads and explicit tradeoff management
- [ ] Discusses candidate generation from multiple sources (followee, social graph, interest-based)
- [ ] Architects serving with pre-computed candidates, real-time ranking, and freshness mechanisms
- [ ] Addresses diversity, exploration, new creator visibility, and well-being guardrails in re-ranking
- [ ] Discusses long-term retention as the ultimate metric, not just CTR

### Hire

- [ ] Asks some questions but misses well-being or creator ecosystem
- [ ] Defines engagement metrics but doesn't include negative signals or guardrails
- [ ] Discusses features with some depth but misses real-time or social proof features
- [ ] Proposes a reasonable model but doesn't fully address multi-objective design
- [ ] Discusses serving at a high level but lacks detail on freshness or caching
- [ ] Mentions diversity but doesn't discuss exploration or new creator visibility

### No Hire

- [ ] Doesn't ask clarifying questions
- [ ] Only mentions CTR as a metric, no negative signals or well-being
- [ ] Lists basic features without engineering depth
- [ ] Proposes a single-objective engagement model
- [ ] No discussion of diversity, exploration, or creator ecosystem
- [ ] No serving architecture or latency discussion
- [ ] No evaluation methodology beyond A/B testing CTR

---

## Key Takeaways

1. **Multi-objective is non-negotiable**: Social media ranking must optimize for positive engagement while minimizing negative signals (hides, reports, unfollows). Single-objective engagement optimization is harmful.

2. **Negative signals are as important as positive ones**: A post with high CTR but high hide rate is clickbait, not good content. Include negative heads in the model.

3. **Diversity prevents filter bubbles**: Enforce diversity in content type, creator, and viewpoint. Without it, users get trapped in echo chambers.

4. **The creator ecosystem matters**: New creators need visibility. Exploration slots and new creator boosts prevent the "rich get richer" problem.

5. **Freshness requires hybrid serving**: Pre-compute candidates for latency, rank in real-time for freshness. Cache with short TTLs.

6. **Well-being is a feature, not a constraint**: Time-limit nudges, consecutive negative content limits, and viewpoint diversity are features that improve long-term retention.

7. **Measure long-term retention, not just CTR**: Short-term engagement gains can lead to long-term user churn. Use 30-day retention as the ultimate metric.

## Walkthrough

???+ example "Step 1: Requirements"

    Social media platform with 500M+ MAU, 100M+ DAU, ~1B feed requests/day (12K QPS avg, 50K peak). P99 latency <100ms. Must balance engagement with user well-being — guardrails against doomscrolling, misinformation, outrage content. Content types: text, images, video/reels, links, stories. Posts must appear within 30 seconds of creation. Creator ecosystem health: new creators need visibility, not just mega-influencers. Multi-objective scoring with negative signal heads.

??? example "Step 2: Metrics"

    **Engagement:** impressions, CTR, like rate, comment rate, share rate, dwell time, session length. **Negative signals:** hide rate, report rate, "see less" rate, scroll-past rate, unfollow rate. **Creator metrics:** creator reach, new creator visibility (<1K followers), content diversity, creator retention. **Well-being guardrails:** consecutive negative content <3 in a row, viewpoint diversity, session recaps (survey-based), time limit nudges. Key insight: maximize positive engagement while minimizing negative signals — score = w1·P(like) + w2·P(comment) − w3·P(hide) − w4·P(report).

??? example "Step 3: Data & Features"

    **User features:** user_id_embedding (128-d), follower_count, interest_categories, activity_level (posts/week, comments/week), session_patterns, content_preferences (by type), negative_signal_rate (historical hide/report). **Content features:** content_type, content_embedding (multimodal text+image), creator_embedding, creator_follower_count, content_age (seconds), engagement_rate, sentiment_score, toxicity_score. **Interaction features:** user_creator_affinity, user_content_similarity (embedding dot product), social_proof (friend engagement count), recency_decay (exponential), position_in_session. **Context features:** time_of_day, day_of_week, device_type, network_type, session_depth. Real-time aggregation via Kafka → Flink: user_engagement_rate_1h, trending_content, creator_velocity.

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[User + Context] --> B[Candidate Generation]
        B --> C[Followee Content<br/>~300 candidates]
        B --> D[Social Graph<br/>~100 candidates]
        B --> E[Interest Discovery<br/>~100 candidates]
        C --> F[Lightweight Ranking<br/>50 features]
        D --> F
        E --> F
        F --> G[200 candidates]
        G --> H[Multi-Task DNN<br/>~200 features]
        H --> I[Click head]
        H --> J[Like head]
        H --> K[Comment head]
        H --> L[Share head]
        H --> M[Long dwell head]
        H --> N[Hide head]
        H --> O[Report head]
        I --> P[Multi-Objective Score]
        J --> P
        K --> P
        L --> P
        M --> P
        N --> P
        O --> P
        P --> Q[Re-Ranking<br/>Diversity + Well-being]
        Q --> R[Top 50 Posts]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Stage 1 — Candidate Generation:** three sources — followee content (pre-computed pool, updated on new post), social graph expansion (friends-of-friends), interest-based discovery. Merged → ~500 candidates. **Stage 2 — Lightweight Ranking:** small GBDT or logistic regression on ~50 features; filters to ~200 candidates. **Stage 3 — Multi-Task DNN:** shared 3-layer backbone (512→256→128) with 7 task-specific heads (click, like, comment, share, dwell>30s as positives; hide, report as negatives). Multi-objective score = Σ(w_positive × P(positive)) − Σ(w_negative × P(negative)). Weights tuned via A/B with long-term retention as ultimate metric. **Stage 4 — Re-Ranking:** diversity (max 3 consecutive from same creator), exploration slots (10 %), new creator boost, well-being guardrail (max 2 consecutive negative-impact posts), ad insertion, freshness boost.

??? example "Step 5: Serving & Monitoring"

    Pipeline: fetch pre-computed candidates (~5ms) → real-time features from Redis (~5ms) → lightweight ranking (~5ms) → multi-task DNN inference (~15ms) → re-ranking (~3ms) → total ~33ms (within 100ms budget). **Caching:** pre-ranked feed for active users (5min TTL, ~60 % hit rate), user features (15min TTL, ~90 %), content features (5min TTL, ~80 %), social proof (15min TTL, ~70 %). **Freshness:** 30-second content ingestion SLA; new posts from close friends bypass cache. **Monitoring:** engagement rates, negative signals (hide/report rate >20 % increase alert), feed diversity (Herfindahl index), new creator reach, latency (p99 >100ms alert). Long-term holdout: 1 % of users see old ranking for 30+ days to measure retention impact. Gradual rollout with automated rollback on guardrail breaches.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must social media feed ranking optimize for multi-objective scores rather than just engagement?", "options": ["Engagement metrics are too expensive to compute", "Pure engagement maximization creates filter bubbles, promotes outrage content, and leads to user burnout and churn", "Engagement is not a useful metric", "Multi-objective is simpler to implement"], "correct": 1, "explanation": "Single-objective engagement optimization creates filter bubbles, promotes outrage (high CTR but harmful), and leads to user burnout. Multi-objective scoring with negative signal heads (P(hide), P(report)) ensures optimization for positive engagement, not just any engagement."}, {"question": "What negative signals should be included as heads in the ranking model?", "options": ["Only report rate", "Hide rate, report rate, and unfollow rate — these actively penalize harmful content in the ranking score", "No negative signals needed", "Only scroll-past rate"], "correct": 1, "explanation": "The multi-objective score subtracts negative signals: S = w1*P(click) + w2*P(like) + w3*P(comment) + w4*P(share) + w5*P(long_dwell) - w6*P(hide) - w7*P(report). A post with high CTR but high hide rate is clickbait, not good content."}, {"question": "How should new creators get visibility in the feed?", "options": ["They shouldn&#39;t — only popular content should be shown", "Exploration slots (10% of feed for non-followed creators) and new creator boost (slight uprank for creators with fewer than 1000 followers)", "Show new creators to everyone simultaneously", "Wait until they have enough followers"], "correct": 1, "explanation": "Without exploration slots and new creator boosts, the \\\"rich get richer\\\" problem makes the platform unusable for new creators. Reserving 10% of feed for discovery and boosting new creators prevents this while maintaining overall feed quality."}, {"question": "What is the latency budget breakdown for a social media feed at 50K QPS?", "options": ["All 100ms for model inference", "~5ms candidate fetch, ~5ms real-time features, ~5ms lightweight ranking, ~15ms full ranking, ~3ms re-ranking = ~33ms total", "100ms for database queries only", "50ms for each component sequentially"], "correct": 1, "explanation": "The pipeline breaks down: fetch pre-computed candidates (~5ms), fetch real-time features from Redis (~5ms), lightweight ranking to filter 500→200 (~5ms), full multi-objective ranking of 200 candidates (~15ms), re-ranking with diversity and business rules (~3ms). Total ~33ms, well within 100ms."}, {"question": "What is the ultimate metric for evaluating social media feed quality beyond CTR?", "options": ["Page views per session", "30-day retention — short-term CTR gains can lead to long-term user churn if the experience is harmful", "Number of posts shown", "Time to first click"], "correct": 1, "explanation": "CTR can be gamed with clickbait. 30-day retention measures whether users keep coming back because they had a positive experience. A feed that maximizes CTR but makes users feel bad will have high short-term engagement but poor long-term retention."}]'></div>

<div class="flashcard-deck" data-deck-id="30-min-feed-ranking" data-cards='[{"front": "Why must social media feed ranking use multi-objective optimization rather than just engagement?", "back": "Pure engagement maximization creates filter bubbles, promotes outrage content, and leads to user burnout and churn."}, {"front": "What negative signals should be included as heads in a feed ranking model?", "back": "Hide rate, report rate, and unfollow rate \u2014 these actively penalize harmful content in the ranking score."}, {"front": "How should new creators get visibility in the feed?", "back": "Exploration slots (10% of feed for non-followed creators) and new creator boost for creators with fewer than 1000 followers."}, {"front": "What is the latency budget breakdown for a social media feed ranking system?", "back": "Candidate gen + feature fetch (~15ms), lightweight ranking (~5ms), heavy ranking (~15ms), re-ranking (~3ms), total under 100ms."}, {"front": "How do you balance engagement and well-being in feed ranking?", "back": "Multi-objective optimization with negative signals weighted heavily, well-being guardrails, and long-term retention as the ultimate metric."}, {"front": "What is the multi-stage ranking architecture for feed ranking?", "back": "Candidate generation, lightweight ranking (filter 500 to 200), heavy multi-objective ranking, and re-ranking with diversity and business rules."}]'></div>
