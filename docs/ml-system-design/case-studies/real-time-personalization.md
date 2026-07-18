---
title: Design a Real-Time Personalization System
tags:
  - ml-system-design
  - case-studies
  - personalization
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Design a Real-Time Personalization System

???+ eli5 "🧸 Explain Like I'm 5"
    Real-time personalization means every user sees a different homepage, sorted and tailored to their current mood and history — not the same page everyone else sees. The system watches what you just clicked (real-time signals), combines it with your longer history, and in under 50 milliseconds decides what to show you. It's like a store that rearranges its shelves for each person as they walk in the door.

## Problem Statement

Design a real-time personalization system for a digital platform (media streaming, news, or e-commerce) with 200M+ active users. The system must personalize the entire user experience — homepage layout, content ordering, notification timing, email content, and in-app messaging — based on real-time user behavior. Personalization decisions must be made in under 50ms, and the system must handle 80K+ QPS during peak hours.

## Clarifying Questions to Ask

- **Personalization surfaces**: How many distinct surfaces need personalization? Each surface may need a different model or policy.
- **Real-time signals**: What defines "real-time"? Sub-second (last click), minute-level (current session), or hour-level (today's behavior)?
- **Exploration vs. exploitation**: How much of the experience should be exploratory (testing new content/strategies) vs. exploitative (showing known preferences)?
- **Cross-channel**: Should personalization be consistent across web, app, email, and push notifications? Does a user's web behavior inform their app experience?
- **Privacy**: Are there constraints on behavioral tracking? GDPR/CCPA opt-out requirements?

## High-Level Architecture

```mermaid
graph LR
    A[User Event<br/>Click/View/Action] --> B[Event Stream<br/>Kafka]
    B --> C[Real-Time Feature<br/>Computation - Flink]
    B --> D[Session State<br/>Manager]
    
    C --> E[Feature Store<br/>Redis]
    D --> E
    
    F[Personalization<br/>Request] --> G[Context Assembler]
    G --> E
    G --> H[Model Router]
    
    H --> I[Content Ranking<br/>Model]
    H --> J[Notification<br/>Timing Model]
    H --> K[Layout<br/>Policy Model]
    
    I --> L[Decision Engine]
    J --> L
    K --> L
    
    L --> M[Exploration<br/>Module]
    M --> N[Personalized<br/>Response]
    
    O[Analytics<br/>Pipeline] --> P["User Segments<br/>& Cohorts"]
    P --> Q[Offline Training<br/>Pipeline]
    Q --> R[Model Registry]
    R --> I
    R --> J
    R --> K
    
    S[A/B Testing<br/>Framework] --> L

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Problem Formulation

### ML Framing

Real-time personalization is a **contextual multi-armed bandit** / **learning-to-rank** hybrid problem:

1. **Content ranking**: Given (user, context, candidate items), rank items by predicted engagement. This is a standard LTR problem.
2. **Notification timing**: Given (user, message), predict the optimal time to send. This is a **survival analysis** or **time-series prediction** problem.
3. **Layout policy**: Given (user, available modules), select the best arrangement. This is a **combinatorial optimization** problem, often solved with a **policy network** or **reinforcement learning**.
4. **Exploration**: Balance exploitation (show best-known content) with exploration (test new content to learn preferences). This is a **bandit** problem.

### Objective Function

- **Content ranking**: Multi-task binary cross-entropy on click, engage (dwell >30s), and convert labels.
- **Notification timing**: Maximize open rate, penalize send frequency. Use a reward function: `reward = opened * value - frequency_penalty`.
- **Layout policy**: Maximize cumulative engagement across all modules on the page. Use REINFORCE or policy gradient methods.
- **Exploration**: Thompson Sampling or Upper Confidence Bound (UCB) for balancing exploration/exploitation.

### Evaluation Metrics

| Component | Offline | Online |
|-----------|---------|--------|
| Content ranking | NDCG@K, Recall@K | CTR, engagement rate, time on platform |
| Notification timing | AUC for open prediction | Open rate, unsubscribe rate |
| Layout policy | Simulated engagement | Page-level engagement, scroll depth |
| Exploration | Regret (cumulative suboptimal decisions) | Long-term engagement growth, discovery rate |

## Step 2: Data

### Data Sources

- **Behavioral events**: 100B+ events/day — page views, clicks, scrolls, searches, purchases, video plays, content completions, shares, saves.
- **Session data**: Session duration, pages visited, content consumed, actions taken, entry/exit points.
- **User profile**: Account age, subscription tier, demographic data (if available), notification preferences, device history.
- **Content metadata**: For each content item: category, tags, publish date, popularity, engagement metrics, content embeddings.
- **Contextual data**: Time of day, day of week, device type, location (country/region), referral source, current trending topics.

### Feature Engineering

- **Real-time features (computed in Flink, <1 sec freshness)**:
  - Last 10 interacted items (as embedding sequence).
  - Current session engagement score (rolling average of dwell time).
  - Items viewed in last 5 minutes.
  - Current content category affinity (updated per event).

- **Session features (updated per session)**:
  - Session depth (number of pages/views).
  - Session engagement trajectory (increasing/decreasing).
  - Primary category of current session.
  - Entry point and referral source.

- **User features (updated daily/hourly)**:
  - 7-day engagement distribution across categories.
  - Preferred content types (articles, videos, products).
  - Average session duration, sessions per day.
  - Notification responsiveness by time of day.
  - Price sensitivity (for e-commerce) or content length preference (for media).

- **Cross features**:
  - User-category-time affinity (e.g., user reads news in morning, watches videos at night).
  - User-device preference (different content on mobile vs. desktop).
  - User-recency preference (prefers fresh vs. evergreen content).

### Labeling

- **Implicit signals**: Clicks (weak positive), dwell >30s (medium positive), saves/shares (strong positive), bounces (weak negative).
- **Explicit signals**: Likes, ratings, subscription actions.
- **Multi-label**: Each interaction generates multiple labels — clicked (0/1), engaged (0/1), converted (0/1).

## Step 3: Model

### Content Ranking Model

- **Architecture**: DCN-V2 (Deep & Cross Network v2) with multi-task heads.
  - Shared bottom: Cross network (4 layers) + Deep network (5-layer MLP: 1024→512→256→128→64).
  - Task heads: Click prediction, engagement prediction, conversion prediction.
  - ~80M parameters (mostly embeddings).
- **Why DCN-V2**: 300+ sparse and dense features demand a model that can handle them without manual engineering. The cross network captures explicit feature interactions, and multi-task learning shares signal across correlated objectives. It's the workhorse of production personalization for a reason.
- **Training**: 50B+ labeled examples (last 30 days). Distributed training on 16x A100 GPUs. Adam optimizer with cosine LR schedule. Retrain daily.
- **Inference**: ONNX Runtime on CPU. ~3ms per sample for 200 candidates.

### Notification Timing Model

- **Architecture**: Gradient-boosted trees (LightGBM) predicting P(open | user, message, send_time).
  - Features: user's historical open rates by hour, message category, day of week, user's timezone, last notification sent time, notification fatigue score.
  - ~500 trees, depth 6.
- **Why LightGBM**: Fast inference, handles tabular features well, interpretable.
- **Training**: 1B+ notification-send events with open/no-open labels. Retrain weekly.
- **Inference**: ~1ms per prediction. Score all 24 hours × 7 days for a user to find optimal send time.

### Layout Policy Model

- **Architecture**: Contextual bandit with a neural network policy.
  - Input: user features, available content modules (8-12 modules per page), module positions.
  - Output: probability distribution over module arrangements.
  - Architecture: 3-layer MLP (256→128→64) with softmax output over a pre-defined set of layout templates (50 templates).
- **Why templates over free-form**: Free-form layout optimization has a combinatorially large action space. Templates reduce it to 50 discrete options, making learning tractable.
- **Training**: Policy gradient (REINFORCE) with baseline. Reward = total engagement on the page. Train on 100M+ page-view sessions.
- **Inference**: ~2ms per request. Score 50 templates, select top-1.

### Exploration Module

- **Thompson Sampling**: For each content slot, maintain a Beta(α, β) posterior over the click probability. Sample from the posterior and select the item with the highest sampled value. This naturally balances exploration (uncertain items get sampled) and exploitation (high-performing items get selected).
- **Epsilon-greedy fallback**: For new content with no posterior, allocate 5% of traffic to random exploration.
- **Budget**: 10-15% of traffic dedicated to exploration to ensure continuous learning.

## Step 4: Serving & Inference

### Serving Flow

```text
Personalization request (80K QPS peak)
  → API Gateway (rate limiting, auth): ~2ms
  → Context Assembly:
      → User features from Redis: ~2ms
      → Session state from Redis: ~2ms
      → Real-time features (last 10 items, session score): ~2ms
  → Model Router: <1ms
  → Parallel model inference:
      → Content ranking (200 candidates × 300 features): ~5ms
      → Layout policy (50 templates): ~2ms
      → Notification timing (precomputed): ~1ms (cached)
  → Exploration module (Thompson Sampling): ~1ms
  → Decision assembly (combine scores, apply exploration): ~2ms
  → Return personalized response
  → Total: ~30ms p99
```

### Scale Numbers

| Metric | Value |
|--------|-------|
| Active users | 200M+ |
| Peak QPS | 80K |
| Events/day | 100B+ |
| Personalization latency p99 | 50ms |
| Content ranking candidates | 200 per request |
| Layout templates | 50 |
| Feature store (Redis) | 3TB, 30 nodes |
| Model parameters (ranking) | ~80M |
| Real-time feature freshness | <1 sec |
| Exploration traffic | 10-15% |
| Retraining frequency | Daily (ranking), weekly (notification, layout) |

### Infrastructure

- **Feature store**: Redis cluster (30 nodes, 3TB) for real-time and user features. Flink streaming jobs compute real-time features from Kafka events.
- **Model serving**: ONNX Runtime on CPU. 100 pods with HPA. Each pod handles ~800 QPS.
- **Kafka**: 100 partitions, handles 100B+ events/day. Flink consumes in real-time with <1 second end-to-end latency.
- **Session store**: Redis for active sessions (TTL: 30 minutes of inactivity). DynamoDB for session history.
- **Experimentation platform**: Multi-armed bandit framework with Thompson Sampling. Supports 50+ concurrent experiments with proper traffic isolation.

## Step 5: Evaluation & Iteration

### Offline Evaluation

- **Content ranking**: NDCG@20, Recall@50 on last 7 days of data.
- **Notification timing**: AUC for open prediction. Segment by notification type (promotional, transactional, social).
- **Layout policy**: Simulated page engagement using a logged policy evaluation (doubly robust estimator).
- **Exploration**: Regret analysis — compare exploration performance against an oracle that always selects the best item.

### A/B Testing

- **Metrics**: Engagement per session, time on platform, content discovery rate (new categories engaged), notification open rate, unsubscribe rate.
- **Guardrails**: Bounce rate, session duration (shouldn't decrease), notification fatigue (unsubscribe rate < 0.5%).
- **Long-term experiments**: Some personalization effects only manifest over weeks (filter bubbles, engagement habit formation). Run long-running holdout experiments (5% of users get non-personalized experience) to measure long-term impact.

### Monitoring

- **Feature drift**: Monitor distribution of top-20 features daily. Alert on significant shifts.
- **Model staleness**: Track NDCG on daily evaluation set. Trigger retraining if NDCG drops >0.5%.
- **Personalization coverage**: Track what fraction of users receive personalized vs. default experience. Alert if coverage drops below 95%.

## Step 6: Edge Cases & Scale

### Cold Start (New Users)

- **Strategy**: Progressive personalization across 3 phases:
  1. **First visit (0 interactions)**: Use population-level popular items, contextual features (device, location, time), and referral source.
  2. **First session (1-5 interactions)**: Use real-time features (last few clicks) with a fast-updating lightweight model (e.g., a nearest-neighbor model in the embedding space).
  3. **Returning user (5+ interactions)**: Full personalization with the complete feature set and model.
- **Bandit exploration**: Allocate 20% of new-user traffic to exploration (vs. 10% for established users) to learn preferences faster.

### Cold Start (New Content)

- New content has no engagement data. Use:
  - Content-based features (title embeddings, category, author) to find similar existing content.
  - Initial CTR estimate from the content-based model.
  - Thompson Sampling naturally explores new content — its wide confidence interval means it gets sampled.
  - New content boost: 10% impression guarantee for the first 24 hours.

### Filter Bubbles & Diversity

- Pure relevance optimization creates filter bubbles where users only see content similar to what they've already engaged with.
- **Diversity mechanisms**:
  - Maximal Marginal Relevance (MMR) in re-ranking: penalize items too similar to already-selected items.
  - Category diversity constraint: ensure at least 3 different categories appear in the top-20.
  - Long-term holdout: 5% of users get a "diverse" policy that intentionally includes out-of-profile content.

### Cross-Channel Consistency

- A user's web behavior should inform their app experience. Strategy:
  - Shared user feature vector in the feature store, updated in real-time regardless of channel.
  - Channel-specific models (different engagement patterns on mobile vs. web) but shared user embeddings.
  - Unified session tracking across channels where possible (same user ID).

### Notification Fatigue

- Too many notifications cause unsubscribes. Mitigation:
  - Per-user notification frequency cap (max 3/day for promotional, 5/day for transactional).
  - Notification fatigue score: track send frequency and open rate over 7 days. If open rate drops below 10%, reduce frequency.
  - Optimal timing model ensures notifications arrive when the user is most likely to engage.

## Common Mistakes

1. **Optimizing only for short-term engagement**: Click-bait and sensational content drive short-term clicks but erode long-term trust. Include long-term metrics (7-day return rate, subscription retention) in evaluation.
2. **Ignoring exploration**: Without exploration, the system converges to a local optimum — always recommending the same popular items. Thompson Sampling provides a principled exploration mechanism.
3. **Not handling feature freshness**: Real-time features (last 5 clicks) are 10x more predictive than daily aggregates. Invest in a streaming feature pipeline with <1 second latency.
4. **Same model for all surfaces**: Homepage, notification, and email personalization have different objectives, constraints, and latency budgets. Use surface-specific models with shared user embeddings.
5. **No long-term evaluation**: A/B tests that measure only 1-week engagement miss filter bubble effects and habit formation. Run long-term holdout experiments to measure sustained impact.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Requirements | 200M users, 80K QPS, 50ms p99, multi-surface personalization |
| 3-7 min | System Architecture | Event stream → real-time features → model routing → exploration → response |
| 7-12 min | Content Ranking | DCN-V2 multi-task, 300+ features, real-time feature freshness |
| 12-15 min | Notification & Layout | LightGBM timing model, contextual bandit for layout templates |
| 15-19 min | Real-Time Features | Flink streaming, <1 sec freshness, session state management |
| 19-23 min | Exploration | Thompson Sampling, 10-15% exploration budget, new content boost |
| 23-27 min | Serving & Scale | Redis feature store, ONNX inference, 30ms p99, auto-scaling |
| 27-30 min | Edge Cases | Cold start (users + content), filter bubbles, notification fatigue |

## Walkthrough

???+ example "Step 1: Requirements"

    Platform with 200M+ active users, 80K QPS peak, personalization latency <50ms p99. Personalizes homepage layout, content ordering, notification timing, email content, and in-app messaging. Real-time signals (last click, current session) must reflect in <1s. Must balance exploitation (known preferences) with exploration (new content discovery) — 10–15 % exploration budget. Cross-channel consistency across web, app, and notifications.

??? example "Step 2: Metrics"

    | Component | Offline | Online |
    |-----------|---------|--------|
    | Content ranking | NDCG@20, Recall@50 | CTR, engagement rate, time on platform |
    | Notification timing | AUC for open prediction | Open rate, unsubscribe rate (<0.5 %) |
    | Layout policy | Simulated engagement | Page-level engagement, scroll depth |
    | Exploration | Regret analysis | Long-term engagement growth, discovery rate |

    Guardrail: bounce rate, session duration (must not decrease). Long-term holdout: 5 % of users get non-personalized experience to measure filter bubble effects.

??? example "Step 3: Data & Features"

    100B+ behavioral events/day (views, clicks, scrolls, purchases, plays). **Real-time features** (Flink, <1s freshness): last 10 interacted items, session engagement score, current category affinity. **Session features:** depth, engagement trajectory, primary category. **User features:** 7-day engagement distribution, preferred content types, average session duration, notification responsiveness by hour. **Cross features:** user-category-time affinity, user-device preference, user-recency preference. Implicit labels with multi-label hierarchy (click weak, dwell >30s medium, save/share strong).

??? example "Step 4: Model Architecture"

    ```mermaid
    graph LR
        A[User + Context] --> B{DCN-V2 Ranker}
        A --> C[LightGBM<br/>Notification Timing]
        A --> D[Contextual Bandit<br/>Layout Policy]
        B --> E[200 candidates → scores]
        C --> F[Optimal send time]
        D --> G[Template selection]
        E --> H[Decision Engine]
        F --> H
        G --> H
        H --> I[Thompson Sampling<br/>Exploration]
        I --> J[Personalized Response]

linkStyle default stroke:#888,stroke-width:1.5px;
```

    **Content ranking:** DCN-V2 with multi-task heads (click, engagement, conversion), ~80M params, cross network (4 layers) + deep MLP (1024→512→256→128→64). **Notification timing:** LightGBM (~500 trees, depth 6) predicting P(open | user, message, send_time). Scores 24×7 = 168 time slots per user. **Layout policy:** contextual bandit with 3-layer MLP policy over 50 pre-defined layout templates. **Exploration:** Thompson Sampling with Beta(α, β) posterior over click probabilities. 10–15 % traffic dedicated to exploration.

??? example "Step 5: Serving & Monitoring"

    Pipeline: context assembly (Redis fetches, ~6ms) → model routing — DCN-V2 ONNX (~5ms for 200 candidates), LightGBM (~1ms), layout policy (~2ms) → Thompson Sampling (~1ms) → decision assembly (~2ms) → total ~30ms p99. Feature store: Redis cluster (30 nodes, 3 TB). Flink streaming jobs maintain real-time features. **Monitoring:** NDCG on daily eval set (alert if drop >0.5 %), feature distribution drift (top-20 features), personalization coverage (alert if <95 %), long-term retention cohorts. A/B platform supports 50+ concurrent experiments.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why does the system use Thompson Sampling rather than epsilon-greedy as its primary exploration strategy?", "options": ["Thompson Sampling is simpler to implement", "Thompson Sampling automatically adjusts exploration intensity based on uncertainty — items with wider confidence intervals get sampled more, providing a principled balance between exploration and exploitation", "Thompson Sampling always converges faster than epsilon-greedy", "Epsilon-greedy cannot be used with real-time features"], "correct": 1, "explanation": "Thompson Sampling maintains a posterior distribution (Beta distribution) over each item&#39;s click probability. Items with high uncertainty naturally get explored more because their sampled values can be high, while well-known high-performing items exploit reliably. This is more adaptive than epsilon-greedy&#39;s fixed random exploration rate."}, {"question": "What is the primary reason the layout policy model uses predefined templates (50 options) instead of generating free-form layouts?", "options": ["Templates load faster on the client", "Free-form layout optimization has a combinatorially large action space that makes learning intractable; templates reduce it to 50 discrete options", "Templates are more visually appealing", "Free-form layouts require more GPU memory during training"], "correct": 1, "explanation": "The number of possible arrangements of 8-12 content modules is factorial, making direct optimization infeasible. By constraining the action space to 50 pre-defined templates, the policy network can output a probability distribution over a manageable set of options, making REINFORCE-style training tractable."}, {"question": "Why must the system run long-term holdout experiments (5% of users getting non-personalized experience) in addition to standard A/B tests?", "options": ["Standard A/B tests cannot measure click-through rate", "Short-term engagement metrics miss filter bubble effects and habit formation that only manifest over weeks of sustained personalization", "Holdout experiments are required by GDPR regulations", "Long-term experiments are cheaper to run than standard A/B tests"], "correct": 1, "explanation": "Pure relevance optimization can create filter bubbles where users only see similar content, potentially eroding long-term engagement. Short-term A/B tests (1-2 weeks) miss these effects. Long-running holdout experiments measure sustained impact on return rates, content discovery, and subscription retention over weeks or months."}, {"question": "Why are real-time features (last 5 clicks, current session score) described as 10x more predictive than daily aggregates?", "options": ["Daily aggregates contain more noise than real-time features", "Real-time features capture the user&#39;s immediate intent within the current session, which is the strongest signal for what they want to engage with right now", "Daily aggregates are too large to fit in memory", "Real-time features are always more recent and recency is the only factor that matters"], "correct": 2, "explanation": "A user&#39;s behavior in the current session (e.g., clicking on tech articles, browsing electronics) reveals immediate intent that daily or weekly aggregates cannot capture. The last few interactions are the strongest predictor of what the user wants next, making sub-second feature freshness critical."}, {"question": "In the notification timing model, why is the reward function defined as `reward = opened * value - frequency_penalty` rather than simply maximizing open rate?", "options": ["Maximizing open rate alone would send notifications at inopportune times", "Maximizing open rate alone would encourage sending as many notifications as possible, causing user fatigue and unsubscribes; the frequency penalty explicitly trades off engagement against notification overload", "The frequency penalty is required by the CAN-SPAM Act", "Open rate cannot be measured reliably in real-time"], "correct": 1, "explanation": "Without a frequency penalty, the model would learn to send more notifications since each additional send has some probability of being opened. The penalty term explicitly models the cost of notification fatigue — excessive sends cause unsubscribes and long-term engagement loss, so the model must balance immediate opens against overall user satisfaction."}]'></div>
