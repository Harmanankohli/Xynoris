---
title: "Multi-Objective Ranking"
tags:
  - ml-system-design
  - recommendation-systems
  - multi-objective-ranking
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Multi-Objective Ranking

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Feed Ranking](feed-ranking.md)

## Problem Statement

Design a ranking model for a social media platform that must simultaneously optimize for multiple, often competing objectives: clicks, likes, shares, comments, purchases, and watch time. A model that maximizes clicks alone will surface clickbait; one that maximizes watch time will promote long but low-quality content. The system must balance these objectives while respecting business constraints and user satisfaction. Serving 50K+ QPS with <100ms latency for ranking 500 candidates.

## Clarifying Questions to Ask

- **Objective hierarchy**: Which objectives are primary (e.g., long-term engagement) vs. secondary (e.g., shares)? How do we handle conflicts — if a post gets clicks but low satisfaction, what wins?
- **Calibration**: Do we need well-calibrated probabilities (e.g., P(click) = 0.3 means 30% of users click) or just correct ranking order? Calibration matters for expected value computation.
- **Business constraints**: Are there hard constraints (e.g., minimum diversity, content policy) or only soft preferences (weighted objectives)?
- **Time horizon**: Are we optimizing for this session, this week, or long-term retention? Short-term engagement and long-term satisfaction often diverge.
- **User segments**: Do different user types (new vs. power users, different demographics) get different objective weights?

## The Multi-Objective Problem

### Why Single-Objective Fails

| Optimized Metric | What Goes Wrong |
|-----------------|-----------------|
| Click-through rate (CTR) | Clickbait dominates — misleading titles, thumbnails |
| Watch time | Long, ramming videos promoted over concise, useful ones |
| Shares | Outrage and controversy spread faster than quality |
| Purchases | Aggressive upselling degrades user experience |
| Likes | Low-effort engagement (memes) over meaningful content |

**The core insight**: No single metric captures "good recommendation." A healthy system balances engagement (clicks, watch time), satisfaction (likes, quality ratings), social value (shares, comments), and business value (purchases, subscriptions).

### Objective Taxonomy

```mermaid
graph LR
    subgraph Engagement
        A[Clicks]
        B[Watch Time]
        C[Session Length]
    end

    subgraph Satisfaction
        D[Likes / Upvotes]
        E[Quality Surveys]
        F[Low Bounce Rate]
    end

    subgraph Social
        G[Shares]
        H[Comments]
        I[Saves / Bookmarks]
    end

    subgraph Business
        J[Purchases]
        K[Subscriptions]
        L[Ad Revenue]
    end

    subgraph Guardrails
        M[Negative Feedback ↓]
        N[Reports ↓]
        O[Bounce Rate ↓]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Multi-Task Learning Architectures

### Shared-Bottom Architecture

The simplest multi-task approach: all tasks share a common trunk of layers, with task-specific heads.

```mermaid
graph TB
    A[Input Features<br/>500+ features] --> B[Shared Bottom<br/>MLP 1024→512→256]
    B --> C[Click Head<br/>MLP 128→64→sigmoid]
    B --> D[Like Head<br/>MLP 128→64→sigmoid]
    B --> E[Share Head<br/>MLP 128→64→sigmoid]
    B --> F[Watch Time Head<br/>MLP 128→64→linear]
    B --> G[Purchase Head<br/>MLP 128→64→sigmoid]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Limitation**: If tasks are dissimilar (e.g., predicting clicks vs. predicting purchases), the shared layers create **negative transfer** — the shared representation compromises on all tasks rather than excelling at any.

### MMoE (Multi-gate Mixture-of-Experts)

MMoE addresses negative transfer by allowing each task to select *which* shared experts to use:

```mermaid
graph TB
    A[Input Features] --> B[Expert 1<br/>MLP 256]
    A --> C[Expert 2<br/>MLP 256]
    A --> D[Expert 3<br/>MLP 256]
    A --> E[Expert 4<br/>MLP 256]

    A --> F[Click Gate<br/>softmax over experts]
    A --> G[Like Gate<br/>softmax over experts]
    A --> H[Share Gate<br/>softmax over experts]

    B --> I[Weighted Sum<br/>per task]
    C --> I
    D --> I
    E --> I
    F --> I
    G --> I
    H --> I

    I --> J[Click Tower]
    I --> K[Like Tower]
    I --> L[Share Tower]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**How it works**: Each task has a **gate network** that produces a softmax distribution over the shared experts. The task-specific input to the tower is the weighted sum of expert outputs, where the weights are learned per-task.

**Why MMoE works**: If click prediction and purchase prediction need different representations, their gate networks will learn to select different experts. If they share signal, they'll select the same experts. The model learns the task relationships automatically.

???+ eli5 "🧸 Explain Like I'm 5"
    Different tasks need different expertise, so each task should pick the experts that help it most. Imagine a team of specialist consultants (the experts). When predicting clicks, the click-task gate picks consultants best at engagement signals; when predicting purchases, the purchase-task gate picks ones who understand buying intent. Each gate learns a softmax weight over the experts — **gate_i** chooses which consultants matter most for task **i**. If two tasks need similar expertise, their gates naturally overlap; if they need different knowledge, the gates diverge. This removes the failure mode where one task's training drags another down — each task gets exactly the expert blend it needs.

**Google's deployment**: YouTube uses MMoE for their ranking model, optimizing for clicks, likes, shares, and watch time simultaneously. The key finding was that MMoE improved all tasks compared to shared-bottom, because it eliminated negative transfer.

### PLE (Progressive Layered Extraction)

PLE extends MMoE with **task-specific experts** alongside shared experts:

```mermaid
graph TB
    A[Input] --> B[Shared Expert 1]
    A --> C[Shared Expert 2]
    A --> D[Click-Specific Expert]
    A --> E[Like-Specific Expert]

    A --> F[Click Gate<br/>selects from shared + click-specific]
    A --> G[Like Gate<br/>selects from shared + like-specific]

    B --> H[Click Tower]
    C --> H
    D --> H
    F --> H

    B --> I[Like Tower]
    C --> I
    E --> I
    G --> I

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Advantage over MMoE**: Tasks that are highly dissimilar get their own dedicated experts, avoiding any interference. Shared experts capture cross-task signal. This is especially useful when one task (e.g., purchases) has much less data than another (e.g., clicks).

### Architecture Selection Guide

| Scenario | Architecture | Why |
|----------|-------------|-----|
| Tasks are highly correlated | Shared-bottom | Shared representation helps all tasks |
| Tasks are moderately related | MMoE | Gates learn which experts to share |
| Tasks are dissimilar or imbalanced | PLE | Task-specific experts prevent negative transfer |
| Very few tasks (2-3) | Shared-bottom with task-specific layers | Simple is often sufficient |
| Many tasks (5+) | MMoE or PLE | Complexity of gating pays off |

## Step 2: Scalarization Methods

### Weighted Sum (Linear Scalarization)

The simplest approach: combine task scores into a single ranking score.

$$\text{score} = \alpha_1 \cdot P(\text{click}) + \alpha_2 \cdot P(\text{like}) + \alpha_3 \cdot P(\text{share}) + \alpha_4 \cdot E[\text{watch time}] + \alpha_5 \cdot P(\text{purchase})$$

<!-- eli5-skip: explained in prose above -->

**Choosing weights**: This is the hardest part. Methods include:

???+ eli5 "🧸 Explain Like I'm 5"
    The hard part is turning several predictions into one ranking number. Each term in the formula is a model output: **P(click)** is the predicted click probability, **P(like)** and **P(share)** are predicted reaction probabilities, **E[watch_time]** is predicted viewing duration, and **P(purchase)** is predicted buy probability. The weights **α₁** through **α₅** say how much each of those signals matters. Set **α₁** too high and clickbait wins — **P(click)** is easy to game with a misleading thumbnail. Emphasize **α₄ · E[watch_time]** and rambling hour-long videos rise. Push **α₅ · P(purchase)** and you get aggressive upselling. There is no single right answer — each choice of **α** values lands at a different point on the Pareto frontier, and A/B testing reveals which trade-off users actually prefer.

| Method | How It Works | Trade-off |
|--------|-------------|-----------|
| Manual tuning | Product managers set weights based on business goals | Simple, but slow iteration and human bias |
| Grid search | Try many weight combinations, evaluate on A/B tests | Expensive — each combination needs an experiment |
| Pareto optimization | Find the Pareto frontier of weight combinations | Principled but complex to implement |
| Uncertainty weighting | Learn weights from task loss variance (Kendall et al.) | Automatic but may not align with business goals |

**Production approach**: Start with business-informed weights (e.g., click=0.3, like=0.2, share=0.15, watch_time=0.25, purchase=0.1), then A/B test variations.

### Pareto Optimization

The Pareto frontier represents all weight combinations where no objective can be improved without worsening another. Finding it:

1. **Random scalarization**: Sample many random weight vectors, train a model for each, evaluate all objectives.
2. **MGDA (Multiple Gradient Descent Algorithm)**: At each training step, find the gradient direction that improves all objectives simultaneously.
3. **EPO (Exact Pareto Optimization)**: Project the gradient onto the Pareto cone at each step.

**Interview angle**: You don't need to implement Pareto optimization, but understanding that the weighted sum is a single point on the Pareto frontier shows depth. The interviewer may ask: "What if the business changes the objective weights?" — the answer is to explore the Pareto frontier offline and pick the appropriate operating point.

## Step 3: Business Rules Integration

Pure model optimization often violates business constraints. Production systems add a **re-ranking layer** after the model:

```mermaid
graph LR
    A[Model Scores<br/>500 candidates] --> B[Re-Ranking Layer]
    B --> C[Hard Constraints]
    B --> D[Soft Adjustments]
    C --> E[Final Ranking]

    subgraph Hard Constraints
        C1["Content Policy: Remove violating items"]
        C2["Diversity: Max 3 items per category in top 20"]
        C3["Freshness: At least 2 items < 24h old"]
        C4["Creator Fairness: Max 2 items per creator"]
    end

    subgraph Soft Adjustments
        D1["Freshness Boost: +10% for items < 6h old"]
        D2["New Creator Boost: +15% for creators < 30 days"]
        D3["Engagement Boost: +5% for items with rising engagement"]
        D4["Diversity Penalty: -10% per duplicate category"]
    end

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Calibration for Business Rules

Business rules often require **expected value** computation (e.g., "expected revenue = P(purchase) × price"). This requires calibrated probabilities:

- **Platt scaling**: Fit a logistic regression on model scores vs. actual outcomes.
- **Isotonic regression**: Non-parametric calibration that fits a monotonic function.
- **Temperature scaling**: Single parameter $\tau$ applied to logits before sigmoid.

**Why calibration matters**: If the model says P(purchase) = 0.3 but actual purchase rate for that score bucket is 0.1, the expected revenue calculation is off by 3x. Business rules built on uncalibrated scores will systematically over- or under-weight certain objectives.

## Step 4: Real-World Systems

### YouTube

YouTube's ranking model is one of the most documented multi-objective systems:

- **Architecture**: MMoE with shared experts and task-specific towers.
- **Objectives**: Watch time, click, like, share, subscribe, survey satisfaction.
- **Key innovation**: They found that predicting **expected watch time** (not just P(watched > 30s)) was the single most important objective. Watch time directly correlates with ad revenue and user satisfaction.
- **Calibration**: YouTube calibrates watch-time predictions to actual watch-time distributions per video category. A 5-minute video with predicted 3-minute watch time should actually average 3 minutes.
- **Serving**: The final score is a weighted combination of all task predictions, with weights tuned via A/B testing over months.

### LinkedIn Feed

LinkedIn optimizes for a unique set of objectives:

- **Engagement**: Clicks, likes, comments, shares.
- **Professional value**: Job applications, connection requests, article reads.
- **Creator satisfaction**: Post impressions, engagement rate for content creators.
- **Platform health**: Diversity of content types, avoidance of political outrage.

**LinkedIn's approach**: They use a **constrained optimization** framework — maximize engagement subject to constraints on content diversity and creator fairness. This is different from pure scalarization because the constraints are hard, not soft.

**Key finding**: LinkedIn discovered that optimizing for "meaningful engagement" (comments, long reads) vs. "reactive engagement" (quick likes, clicks) led to dramatically different feed quality. They shifted weights toward meaningful engagement and saw 10%+ improvement in user-reported satisfaction.

## Step 5: Design Decisions and Trade-offs

### Short-Term vs. Long-Term Optimization

| Time Horizon | Optimized For | Risk |
|-------------|--------------|------|
| Per-request | Click probability | Clickbait, filter bubbles |
| Per-session | Session engagement | Aggressive attention capture |
| Weekly | Return visits, retention | May sacrifice per-session engagement |
| Monthly | User satisfaction, LTV | Hard to measure, slow feedback loop |

**Production approach**: Use per-request model predictions as features, but set weights based on longer-term A/B test results (7-14 day experiments). Monitor long-term guardrail metrics (user return rate, satisfaction surveys) alongside short-term engagement.

### Diversity Injection

Multi-objective ranking can still produce homogeneous results (all top items are similar). Diversity mechanisms:

- **MMR (Maximal Marginal Relevance)**: Iteratively select items that maximize $\lambda \cdot \text{relevance} - (1-\lambda) \cdot \text{max similarity to selected}$.
- **DPP (Determinantal Point Process)**: Probabilistic model that jointly optimizes relevance and diversity. Produces diverse sets without greedy iteration.
- **Category caps**: Hard constraint — max N items per category in top-K.

### Calibrated vs. Uncalibrated

| Aspect | Calibrated | Uncalibrated |
|--------|-----------|--------------|
| Ranking quality | Same (order preserved) | Same |
| Expected value computation | Accurate | Biased |
| Business rule integration | Clean | Requires ad-hoc adjustment |
| Training complexity | Higher (need calibration layer) | Lower |
| Multi-objective combination | Weights are interpretable | Weights are opaque |

**Recommendation**: Calibrate if you combine model scores with business rules or expected value calculations. Uncalibrated is fine if you only care about ranking order.

## Common Mistakes

1. **Optimizing for clicks alone**: This is the most common and most damaging mistake. Clicks are easy to game with clickbait. Always combine with satisfaction signals.
2. **Ignoring calibration**: Combining uncalibrated P(click) and uncalibrated P(purchase) with equal weights is meaningless if the scales differ by 10x.
3. **Too many objectives**: Every additional objective adds complexity and reduces the signal for each. Start with 2-3 primary objectives and add more only when A/B tests show value.
4. **Static weights**: Business priorities change quarterly. Hard-coding weights means expensive model retraining for every priority shift. Use a configurable re-ranking layer.
5. **No guardrails**: A model that maximizes engagement but increases user complaints or content policy violations is a net negative. Always monitor guardrail metrics.

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0–3 min | Problem & Motivation | Single-objective fails (clickbait, filter bubbles). Need multi-objective. |
| 3–8 min | Architecture | Shared-bottom → MMoE → PLE progression. Explain when each is appropriate. |
| 8–13 min | Objective Combination | Weighted sum with learned/manual weights. Pareto optimization. Calibration. |
| 13–18 min | Business Rules | Hard constraints (diversity, policy) and soft adjustments (freshness boost). |
| 18–23 min | Real Systems | YouTube MMoE (watch time focus), LinkedIn constrained optimization. |
| 23–27 min | Trade-offs | Short-term vs. long-term, diversity injection (MMR, DPP), calibration. |
| 27–30 min | Edge Cases | New users (default weights), objective conflicts, A/B test protocol. |

## Connections

- **[Feed Ranking](feed-ranking.md)**: Multi-objective ranking in action — Meta's feed ranking uses MMoE with 100+ task heads for engagement and integrity signals.
- **[Generative Recommenders](generative-recommenders.md)**: Generative models offer an alternative paradigm for multi-objective retrieval, directly generating item candidates conditioned on user intent.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What problem does MMoE solve compared to shared-bottom multi-task architecture?", "options": ["MMoE trains faster than shared-bottom", "MMoE eliminates negative transfer by allowing each task to select which shared experts to use via learned gate networks", "MMoE uses fewer parameters than shared-bottom", "MMoE requires no task-specific heads"], "correct": 1, "explanation": "In shared-bottom architectures, dissimilar tasks force shared layers to compromise on all objectives. MMoE introduces gate networks per task that learn softmax distributions over shared experts, allowing tasks with different data requirements to select different expert combinations, eliminating negative transfer."}, {"question": "Why is probability calibration important when combining multiple objective scores for ranking?", "options": ["Calibration improves training convergence", "If P(purchase)=0.3 but actual rate is 0.1, expected revenue calculations are off by 3x, causing business rules to systematically over-weight certain objectives", "Calibration is only needed for binary classification", "Uncalibrated models always rank better than calibrated ones"], "correct": 1, "explanation": "Business rules often compute expected values (e.g., expected revenue = P(purchase) x price). If model scores are uncalibrated, the expected value computations are biased, and the weighted combination of objectives becomes meaningless because the score scales differ by orders of magnitude."}, {"question": "What is the Pareto frontier in the context of multi-objective ranking?", "options": ["The set of models that achieve the highest accuracy", "All weight combinations where no objective can be improved without worsening another", "The point where all objectives are maximized simultaneously", "The intersection of all constraint boundaries"], "correct": 1, "explanation": "The Pareto frontier represents the set of optimal trade-off points. Any point on the frontier cannot be improved in one objective without degrading another. The weighted sum approach selects a single point on this frontier; exploring the frontier offline allows quick adaptation when business priorities change."}, {"question": "What key finding did YouTube report about their multi-objective ranking model?", "options": ["Click prediction was the most important objective", "Predicting expected watch time was the single most important objective, directly correlating with ad revenue and user satisfaction", "Share prediction drove the most business value", "All objectives were equally important"], "correct": 1, "explanation": "YouTube discovered that expected watch time prediction was the most valuable single objective. They calibrate watch-time predictions to actual distributions per video category, ensuring a 5-minute video with predicted 3-minute watch time actually averages 3 minutes. This directly maps to ad revenue and satisfaction."}, {"question": "What is the difference between short-term and long-term optimization in multi-objective ranking?", "options": ["They use different model architectures", "Per-request optimization maximizes clicks (risking clickbait), while weekly/monthly optimization targets retention and satisfaction (harder to measure but more valuable)", "Short-term optimization always outperforms long-term", "Long-term optimization does not require A/B testing"], "correct": 1, "explanation": "Per-request model predictions are used as features, but objective weights should be set based on longer-term A/B test results (7-14 day experiments). Monitoring long-term guardrail metrics like user return rate and satisfaction surveys alongside short-term engagement ensures the system does not sacrifice retention for clicks."}]'></div>

<div class="flashcard-deck" data-deck-id="multi-objective-ranking" data-cards='[{"front": "What problem does MMoE solve compared to shared-bottom multi-task architecture?", "back": "MMoE eliminates negative transfer by allowing each task to select which shared experts to use via learned gate networks, so dissimilar tasks do not compromise shared representations."}, {"front": "Why is probability calibration critical when combining multiple objective scores?", "back": "If P(purchase)=0.3 but actual rate is 0.1, expected revenue calculations are off by 3x. Uncalibrated scores cause business rules to systematically over- or under-weight objectives."}, {"front": "What is the Pareto frontier in multi-objective ranking?", "back": "All weight combinations where no objective can be improved without worsening another. Each point on the frontier represents a different trade-off between competing objectives."}, {"front": "How does PLE extend MMoE?", "back": "PLE adds task-specific experts alongside shared experts. Highly dissimilar tasks get dedicated experts to avoid interference, while shared experts capture cross-task signal."}, {"front": "What happens when optimizing for a single objective like CTR?", "back": "Clickbait dominates with misleading titles and thumbnails. Watch time optimization promotes long rambling content. Shares amplify outrage. A healthy system balances multiple objectives."}, {"front": "Why should business rules be applied in a re-ranking layer rather than hard-coded in the model?", "back": "Business priorities change quarterly. A configurable re-ranking layer with hard constraints and soft adjustments allows changes without expensive model retraining."}, {"front": "How does LinkedIn handle multi-objective feed ranking?", "back": "LinkedIn uses a constrained optimization framework maximizing engagement subject to hard constraints on content diversity and creator fairness, shifting weights toward meaningful engagement."}]'></div>

