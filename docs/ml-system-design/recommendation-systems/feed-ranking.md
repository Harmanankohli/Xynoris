---
title: "Feed Ranking"
tags:
  - ml-system-design
  - recommendation-systems
  - feed-ranking
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Feed Ranking

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Multi-Objective Ranking](multi-objective-ranking.md)

## Problem Statement

Design the ranking system for a social media feed (Meta, LinkedIn, Twitter/X style) with 500M+ daily active users. The feed mixes organic content (posts from friends, followed accounts, groups), creator content (suggested posts from unfollowed creators), and monetized content (ads, promoted posts). The system must rank hundreds of candidate posts in real-time while balancing engagement, content integrity, diversity, and monetization. End-to-end latency must stay under 300ms at the 99th percentile for 200K+ QPS.

## Clarifying Questions to Ask

- **Content mix**: What's the ratio of organic vs. creator vs. monetized content? Meta's feed is ~50% organic, ~30% creator suggestions, ~20% ads.
- **Integrity requirements**: How aggressively should we downrank misinformation, clickbait, and low-quality content? This can conflict with engagement optimization.
- **Creator ecosystem**: Should the system promote new creators or favor established ones? How do we balance creator reach with user satisfaction?
- **Real-time signals**: How quickly should a user's engagement (likes, comments) on one post affect the ranking of the next post?
- **Monetization constraints**: Are there minimum ad frequency requirements? How do we blend ads without degrading organic experience?

## Multi-Stage Pipeline

Social media feed ranking is a **multi-stage pipeline** — each stage reduces the candidate set while increasing model complexity:

```mermaid
graph TB
    A[All Possible Posts<br/>Billions] --> B["Stage 1: Candidate Sourcing<br/>~10,000 candidates"]

    B --> C["Stage 2: First-Pass Ranking<br/>Lightweight model, ~500 candidates"]
    C --> D["Stage 3: Second-Pass Ranking<br/>Heavy model, ~100 candidates"]
    D --> E["Stage 4: Blending<br/>Mix organic + creator + ads"]
    E --> F["Stage 5: Insertion<br/>Insert into feed position"]
    F --> G[Final Feed<br/>~30-50 posts served]

    H[Content Integrity<br/>Policy, Misinformation, Spam] --> C
    H --> D
    H --> E

    I["Diversity & Freshness<br/>Category caps, Recency boost"] --> E
    I --> F

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Why Multi-Stage?

| Stage | Candidates In | Candidates Out | Model Complexity | Latency Budget |
|-------|--------------|----------------|-----------------|----------------|
| Candidate Sourcing | Billions | ~10,000 | Rules + lightweight models | 50ms |
| First-Pass Ranking | ~10,000 | ~500 | Medium DNN (~10M params) | 80ms |
| Second-Pass Ranking | ~500 | ~100 | Large DNN (~100M+ params) | 100ms |
| Blending + Insertion | ~100 | ~30-50 | Business rules + heuristics | 30ms |
| **Total** | | | | **~300ms** |

## Step 1: Candidate Sourcing

### Sources

Candidate sourcing retrieves posts the user *might* see from multiple sources in parallel:

| Source | How It Works | Typical Candidates |
|--------|-------------|-------------------|
| Social graph | Posts from friends, followed accounts, joined groups | 5,000-8,000 |
| Creator suggestions | Two-tower ANN retrieval for unfollowed creators | 1,000-2,000 |
| Trending/viral | Posts with high engagement velocity in user's network | 500-1,000 |
| Saved/bookmarked | Posts the user saved but hasn't engaged with yet | 100-200 |
| Notifications | Posts triggering notification (mentioned, commented) | 50-100 |

**Social graph sourcing** is the largest source but also the most constrained — it only includes posts from accounts the user follows. The key challenge is **recency**: with thousands of followed accounts, there are too many recent posts to show all of them. The system must select the ~5000 most promising candidates.

### Real-Time vs. Cached

| Approach | Latency | Freshness | Use Case |
|----------|---------|-----------|----------|
| Pre-computed (batch) | <5ms | Hours old | Social graph candidates, historical affinities |
| Cached with TTL | <10ms | Minutes old | Trending posts, creator suggestions |
| Real-time | 20-50ms | Seconds old | Posts from close friends, breaking news |

**Production approach**: Pre-compute social graph candidates every 15 minutes (batch job that fetches recent posts from followed accounts). Cache creator suggestions with 5-minute TTL. Fetch real-time candidates (close friends' posts, breaking news) on each request.

## Step 2: First-Pass Ranking

The first-pass ranker quickly scores ~10,000 candidates to select ~500 for the expensive second-pass model.

### Model Architecture

- **Features**: User features (demographics, recent engagement history), item features (post type, creator, age), interaction features (user-creator affinity, topic preference).
- **Model**: A 3-layer MLP (512 → 256 → 128) with feature hashing for sparse features. ~10M parameters.
- **Inference**: ONNX Runtime on CPU, ~0.1ms per candidate. For 10,000 candidates: ~1 second total (parallelized across 10 CPU cores = 100ms).

### Key Signals

| Signal Category | Examples | Importance |
|----------------|----------|-----------|
| User-creator affinity | Past engagement rate with this creator | Very high |
| Content type preference | User engages more with videos than text | High |
| Recency | Post age (exponential decay) | High |
| Social proof | Number of friends who engaged | Medium |
| Topic match | Post topic vs. user interest profile | Medium |
| Creator quality | Historical engagement rate of creator | Medium |

### Integrity Pre-Filter

Before the first-pass ranker, apply a lightweight content integrity filter:

- **Spam classifier**: Remove posts flagged as spam (>95% precision).
- **Policy violation**: Remove posts violating community standards (hate speech, violence).
- **Misinformation tag**: Downrank (not remove) posts tagged by fact-checkers.

This filter runs on every candidate and removes ~5-10% of posts before ranking.

## Step 3: Second-Pass Ranking

The second-pass ranker is the **most important model** in the pipeline. It scores ~500 candidates with high accuracy to select the final ~100.

### Model Architecture

- **Multi-task model** (MMoE or PLE): Predicts P(click), P(like), P(comment), P(share), P(hide), expected watch time.
- **Features**: 500+ features including cross-features (user × item), sequential features (last 50 engagements), and content features (text embedding, image embedding).
- **Model size**: ~100M+ parameters. 5-layer MLP with cross-network (DCN-V2) in parallel.
- **Inference**: GPU-accelerated, ~2ms per candidate. For 500 candidates: ~1 second (batched on GPU).

### Multi-Objective Score

The ranking score is a weighted sum of positive engagement signals minus negative ones.

$$\text{score} = \alpha_1 P(\text{click}) + \alpha_2 P(\text{like}) + \alpha_3 P(\text{comment}) + \alpha_4 P(\text{share}) + \alpha_5 E[\text{watch time}] - \alpha_6 P(\text{hide}) - \alpha_7 P(\text{report})$$

<!-- eli5-skip: explained in prose above -->

The negative terms ($P(\text{hide})$, $P(\text{report})$) penalize content that users actively dislike. This is the **integrity integration** — harmful content that gets clicks but also gets hidden gets a net negative score.

???+ eli5 "🧸 Explain Like I'm 5"
    The ranking score is a signed tally: positive signals add, negative ones subtract. **P(click)**, **P(like)**, **P(comment)**, and **P(share)** are the model's predicted probabilities for each reaction — each multiplied by its importance weight (**α₁** through **α₄**) to say how much it counts. **E[watch_time]** adds expected viewing duration, scaled by **α₅**. Then integrity enters the formula as subtracted terms: **α₆ · P(hide)** penalizes posts users actively dismiss, and **α₇ · P(report)** penalizes harmful content. A sensational headline might drive **P(click)** high but also push **P(hide)** and **P(report)** up — the net **score** sinks below a genuinely good post. That sign flip is what stops the feed from becoming a clickbait circus — integrity is baked into the ranking formula, not bolted on as a post-hoc filter.

## Step 4: Content Integrity Integration

### Why Integrity Can't Be Post-Hoc

If integrity is applied only after ranking (as a filter), the model will learn to maximize engagement including engagement with harmful content. Integrity signals must be **in the ranking model's objective**:

```mermaid
graph TB
    A[Ranking Model] --> B["P(click)"]
    A --> C["P(like)"]
    A --> D["P(share)"]
    A --> E["P(hide) ← NEGATIVE"]
    A --> F["P(report) ← NEGATIVE"]
    A --> G[Misclassification Score ← NEGATIVE]

    B --> H[Weighted Multi-Objective Score]
    C --> H
    D --> H
    E --> H
    F --> H
    G --> H

    H --> I[Final Ranking]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Integrity Signals

| Signal | What It Captures | Integration |
|--------|-----------------|-------------|
| P(hide post) | User doesn't want to see this | Negative weight in score |
| P(report) | Content violates norms | Negative weight, + policy review trigger |
| Misinformation score | Fact-checker assessment | Negative weight, cap on distribution |
| Clickbait score | Sensationalist headline | Negative weight |
| Engagement bait | "Like if you agree" patterns | Negative weight |
| Click-to-hide ratio | High clicks + high hides = problematic | Monitor and downrank |

### Counteracting Engagement Bait

Engagement bait ("Like this if you're a true fan!") generates high engagement signals but degrades user experience:

1. **Classifier**: Train a separate model to detect engagement bait patterns.
2. **Score adjustment**: Apply a penalty to posts classified as engagement bait.
3. **Creator penalty**: Repeat offenders get reduced distribution for all future posts.

## Step 5: Diversity and Blending

### Diversity Injection

After ranking, the top 100 posts may be dominated by a single content type, creator, or topic. Diversity mechanisms ensure a varied feed:

| Mechanism | How It Works | Effect |
|-----------|-------------|--------|
| Category caps | Max 3 posts per category in top 30 | Prevents topic domination |
| Creator caps | Max 2 posts per creator in top 30 | Prevents single-creator domination |
| Content type mixing | Alternate text, image, video | Varied consumption experience |
| MMR (Maximal Marginal Relevance) | Penalize posts similar to already-selected ones | Intra-list diversity |
| Exploration slots | 2-3 slots for content outside user's bubble | Serendipity |

### Content Blending

The feed must mix different content types with controlled ratios:

```text
For each feed position (1-30):
    if position is ad_slot:
        Select from ad candidates (highest bid × relevance)
    elif position is creator_slot:
        Select from creator suggestions (ranked by model)
    else:
        Select from organic candidates (ranked by model)
```

**Ad insertion**: Ads are inserted at fixed positions (every 4th-5th slot). The ad ranking model is separate but uses the same user features. Ad relevance score = bid × P(click) × quality_score.

**Creator suggestions**: Typically 30-40% of the feed. Creator posts are ranked by the same model but with a creator-reach boost for new creators and a freshness boost for recent posts.

### Freshness vs. Relevance

| Approach | How It Works | Trade-off |
|----------|-------------|-----------|
| Time-decay score | Multiply by $e^{-\lambda \cdot \text{age}}$ | Simple, may surface stale-viral content |
| Recency boost | +X% per hour of freshness | Tunable, but arbitrary |
| Position-based freshness | Earlier positions prefer fresh content | Natural mixing |
| Separate freshness model | Predict "would user want to see this now?" | Best quality, most complex |

???+ eli5 "🧸 Explain Like I'm 5"
    Relevance fades with age, so fresh posts should outrank yesterday's viral hit. The time-decay formula multiplies a post's score by **e^{−λ · age}**, where **age** is hours since posting and **λ** sets how fast it fades. Breaking news gets a steep **λ** so it drops off within hours; an evergreen recipe gets a gentle **λ** so it stays visible for days. Without decay, a post that went viral yesterday would keep dominating your feed a week later and bury the new things you haven't seen.

**Meta's approach**: They use a time-decay with different rates for different content types. Breaking news decays in hours; evergreen content decays in days.

## Step 6: Real-World Systems

### Meta (Facebook/Instagram)

Meta's feed ranking is one of the most sophisticated systems:

- **Candidate sourcing**: Thousands of candidates from social graph, pages, groups, and creator suggestions. Pre-computed every 15 minutes.
- **Ranking**: Multi-task MMoE model with 100+ task heads (click, like, comment, share, hide, report, dwell time, etc.). The model is so large it requires model parallelism across GPUs.
- **Integrity**: Separate integrity models run in parallel with ranking. Integrity scores are features *into* the ranking model, not post-hoc filters.
- **Personalization depth**: Meta's model uses features like "how many times has the user seen posts from this creator in the last 24 hours" — extremely fine-grained engagement history.
- **A/B testing**: Meta runs hundreds of concurrent experiments. Each model improvement is validated on 1% of traffic for 1-2 weeks before full rollout.

### LinkedIn Feed

LinkedIn's feed has unique characteristics:

- **Content types**: Text posts, articles, images, videos, job postings, company updates, newsletters.
- **Professional signals**: Industry, job function, seniority level, skills, company size.
- **Creator ecosystem**: LinkedIn heavily promotes "creator mode" content to incentivize posting.
- **Quality over engagement**: LinkedIn discovered that optimizing for engagement alone promoted low-quality viral posts. They shifted to "dwell time" and "meaningful engagement" (comments, reshares) as primary signals.
- **Feed diversity**: LinkedIn explicitly caps the number of posts from any single creator and ensures a mix of content types (not all text posts or all videos).

**Key insight from LinkedIn**: They introduced a "knowledge and advice" classifier that identifies educational content and boosts it. This improved user satisfaction metrics despite lower raw engagement.

## Step 7: Serving Architecture

```mermaid
graph TB
    subgraph Request Flow
        A[User Opens Feed] --> B[API Gateway<br/>Rate Limiting, Auth]
        B --> C["Feature Fetch<br/>Redis, &lt;5ms"]
        B --> D[Candidate Sourcing<br/>Pre-computed + Real-time]
        D --> E[First-Pass Ranker<br/>CPU, 100ms]
        E --> F[Second-Pass Ranker<br/>GPU, 100ms]
        F --> G[Integrity Filter + Scoring]
        G --> H[Diversity + Blending]
        H --> I[Ad Insertion]
        I --> J[Response<br/>30-50 posts]
    end

    subgraph Background
        K[User Events Stream<br/>Kafka] --> L[Feature Pipeline<br/>Flink]
        L --> M[Feature Store<br/>Redis + Offline]
        K --> N[Training Data<br/>S3/HDFS]
        N --> O[Model Training<br/>GPU Cluster]
        O --> P[Model Registry]
        P --> E
        P --> F
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| DAU | 500M+ |
| QPS | 200K+ |
| P99 latency | 300ms |
| Candidate sourcing | 50ms |
| First-pass ranking | 80ms |
| Second-pass ranking | 100ms |
| Blending + insertion | 30ms |
| Posts ranked per request | ~500 |
| Model parameters | 100M+ |
| Features | 500+ |
| Training data | ~10B events/day |

## Common Mistakes

1. **Ranking then filtering for integrity**: If integrity is a post-hoc filter, the model learns that harmful content gets engagement. Integrate integrity signals into the ranking objective.
2. **No diversity mechanism**: Pure relevance optimization creates a monotone feed. Users get bored and churn even if each individual post is "relevant."
3. **Ignoring creator health**: If the system only promotes established creators, new creators never get traction. Include creator-reach balancing.
4. **Stale features**: Using features computed hours ago when the user's most recent engagement (last 5 minutes) is the strongest signal. Invest in streaming feature pipeline.
5. **Treating all surfaces the same**: The feed, stories, reels, and notifications have different user intent. Each surface needs its own ranking model or at least different objective weights.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Requirements | 500M DAU, mixed content types, 300ms p99, integrity requirements |
| 3–8 min | Multi-Stage Pipeline | Candidate sourcing → first-pass → second-pass → blending → insertion |
| 8–13 min | Candidate Sourcing | Social graph, creator suggestions, trending. Real-time vs. cached |
| 13–18 min | Ranking Models | First-pass (light DNN), second-pass (MMoE multi-task). 500+ features |
| 18–22 min | Integrity Integration | P(hide), P(report), engagement bait detection. Integrity in objective, not post-hoc |
| 22–26 min | Diversity & Blending | Category caps, MMR, content type mixing, ad insertion |
| 26–30 min | Real Systems & Trade-offs | Meta (MMoE, 100+ tasks), LinkedIn (quality over engagement), serving architecture |

## Connections

- **[Multi-Objective Ranking](multi-objective-ranking.md)**: Feed ranking is a concrete application of the multi-objective ranking framework — MMoE, weight tuning, and calibration patterns apply directly.
- **[Sequential Recommendations](sequential-recommendations.md)**: Session-based models capture the real-time user interest signals that feed ranking models consume as features.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must integrity signals be integrated into the ranking objective rather than applied as post-hoc filters?", "options": ["Post-hoc filters are computationally expensive", "If integrity is post-hoc, the model learns to maximize engagement including harmful content that gets clicks", "Post-hoc filters cannot be tuned", "Integrity signals are not available at ranking time"], "correct": 1, "explanation": "When integrity is only a post-rank filter, the ranking model optimizes purely for engagement and learns that harmful content generates high engagement signals. By including P(hide) and P(report) as negative terms in the multi-objective score, the model learns to downweight content that triggers negative user reactions."}, {"question": "What is the purpose of MMR (Maximal Marginal Relevance) in feed ranking?", "options": ["To maximize click-through rate on all posts", "To penalize posts similar to already-selected ones, ensuring intra-list diversity", "To boost posts from verified accounts", "To increase the ranking score of newer posts"], "correct": 1, "explanation": "MMR iteratively selects items that maximize a combination of relevance and novelty. By penalizing similarity to already-selected posts, it prevents the feed from being dominated by a single content type, topic, or creator, improving user experience through diversity."}, {"question": "What model architecture does Meta use for their second-pass feed ranking?", "options": ["A simple logistic regression with 50 features", "A multi-task MMoE model with 100+ task heads predicting clicks, likes, comments, shares, hide, reports, and dwell time", "A single-tower neural network for click prediction", "A rule-based system with hand-tuned weights"], "correct": 1, "explanation": "Meta uses a massive multi-task MMoE (Multi-gate Mixture-of-Experts) model with over 100 task heads. The model is so large it requires model parallelism across GPUs. It predicts dozens of engagement signals simultaneously, with the final ranking score being a weighted combination of these predictions."}, {"question": "What key insight did LinkedIn discover about engagement optimization?", "options": ["Maximizing raw engagement always improves user satisfaction", "Optimizing for meaningful engagement (comments, long reads) vs reactive engagement (quick likes) dramatically improved feed quality and user-reported satisfaction", "Engagement optimization is not important for LinkedIn", "All engagement signals should be weighted equally"], "correct": 1, "explanation": "LinkedIn found that optimizing for quick reactive engagement promoted low-quality viral posts. By shifting weights toward meaningful engagement signals like comments, reshares, and long reads, they saw 10%+ improvement in user-reported satisfaction despite lower raw engagement metrics."}, {"question": "Why is a multi-stage pipeline necessary for social media feed ranking?", "options": ["Single-stage ranking is technically impossible", "Each stage reduces the candidate set while increasing model complexity to balance latency and ranking quality within the 300ms budget", "Multi-stage pipelines are simpler to debug", "It is only needed for platforms with over 1 billion users"], "correct": 1, "explanation": "With billions of possible posts, scoring all candidates with a heavy model is infeasible within latency constraints. The pipeline progressively narrows candidates: sourcing (10K) with rules, first-pass (500) with a light DNN, second-pass (100) with a heavy multi-task model, then blending and insertion, each stage fitting within its latency budget."}]'></div>

<div class="flashcard-deck" data-deck-id="feed-ranking" data-cards='[{"front": "Why must integrity signals be integrated into the ranking objective rather than post-hoc?", "back": "If integrity is only a post-rank filter, the model learns to maximize engagement including harmful content. Including P(hide) and P(report) as negative terms in the score downweights problematic content."}, {"front": "What is the purpose of MMR in feed ranking?", "back": "Maximal Marginal Relevance iteratively selects items balancing relevance and novelty. It penalizes posts similar to already-selected ones to ensure intra-list diversity."}, {"front": "What model architecture does Meta use for second-pass feed ranking?", "back": "A multi-task MMoE model with 100+ task heads predicting clicks, likes, comments, shares, hide, reports, and dwell time. The model is so large it requires model parallelism across GPUs."}, {"front": "What are the stages of the social media feed ranking pipeline?", "back": "Stage 1: Candidate sourcing (billions to 10K). Stage 2: First-pass ranking (10K to 500). Stage 3: Second-pass ranking (500 to 100). Stage 4: Blending. Stage 5: Insertion."}, {"front": "How does the multi-objective score work in feed ranking?", "back": "Score = weighted sum of positive signals (click, like, comment, share, watch time) minus negative signals (hide, report). This bakes integrity into the ranking formula."}, {"front": "How does LinkedIn differentiate its feed ranking from Meta?", "back": "LinkedIn prioritizes dwell time and meaningful engagement (comments, reshares) over raw clicks. They use a knowledge and advice classifier to boost educational content despite lower raw engagement."}, {"front": "What diversity mechanisms prevent monotone feeds?", "back": "Category caps (max 3 per category), creator caps (max 2 per creator), MMR for intra-list diversity, content type mixing, and exploration slots for content outside user bubble."}]'></div>

