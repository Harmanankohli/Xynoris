---
title: "Recommendation Systems"
tags:
  - ml-system-design
  - recommendation-systems
  - "difficulty: beginner"
last_reviewed: 2026-07
---
# Recommendation Systems

## Why Recommendations Dominate ML System Design Interviews

Recommendation systems are the **single most common ML system design interview topic**. Every major tech company — Meta, Google, Netflix, Spotify, Amazon, LinkedIn, TikTok, Uber, Airbnb — has recommendations at the core of their product. If you're interviewing for an ML engineer role at any consumer-facing company, you will almost certainly get a recommendation question.

**Why they're so popular with interviewers**:
- They touch every layer of the ML stack: data pipelines, feature engineering, model architecture, serving infrastructure, evaluation, and experimentation.
- They require balancing competing objectives (engagement vs. satisfaction, relevance vs. diversity, speed vs. accuracy).
- They have real scale constraints (millions of QPS, sub-second latency, billions of items).
- They test both ML depth (model architecture, loss functions, training) and systems depth (serving, caching, indexing).

```mermaid
flowchart LR
    ROOT["Recommendation Systems"]

    subgraph SG0["Collaborative Filtering"]
        N0_0["Matrix Factorization"]
        N0_1["ALS"]
        N0_2["NCF"]
    end

    subgraph SG1["Two-Tower Models"]
        N1_0["Retrieval"]
        N1_1["ANN Search"]
    end

    SG2["Content-Based Recommendations"]

    subgraph SG3["Multi-Objective Ranking"]
        N3_0["MMoE"]
        N3_1["PLE"]
    end

    SG4["Feed Ranking"]

    SG5["Sequential Recommendations"]

    SG6["Cold-Start Strategies"]

    SG7["Generative Recommenders"]

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3
    ROOT --> SG4
    ROOT --> SG5
    ROOT --> SG6
    ROOT --> SG7

linkStyle default stroke:#888,stroke-width:1.5px;
```

## The Standard Recommender Pipeline

Every production recommendation system follows the same multi-stage architecture. Understanding this pipeline is the foundation for every recommendation case study.

```mermaid
graph TB
    subgraph Offline
        A[User Events<br/>Clicks, Views, Purchases] --> B[Feature Pipeline<br/>Spark / Flink]
        B --> C[Feature Store<br/>Redis + Offline]
        A --> D[Training Data<br/>S3 / HDFS]
        D --> E[Model Training<br/>GPU Cluster]
        E --> F[Model Registry<br/>Versioned Models]
    end

    subgraph Online
        G[User Request] --> H[API Gateway]
        H --> I["User Feature Fetch<br/>Redis, &lt;5ms"]
        H --> J["Stage 1: Retrieval<br/>100M → 1000 items"]
        J --> K["Stage 2: Pre-Ranking<br/>1000 → 200 items"]
        K --> L["Stage 3: Ranking<br/>200 → 50 items"]
        L --> M["Stage 4: Re-Ranking<br/>Business Rules, Diversity"]
        M --> N[Response<br/>20-50 items to client]
    end

    F --> J
    F --> K
    F --> L
    C --> I
    C --> J
    C --> K
    C --> L

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Stage Breakdown

| Stage | Candidates In | Candidates Out | Model Type | Latency Budget |
|-------|--------------|----------------|------------|----------------|
| **Retrieval** | 100M+ (full catalog) | ~1,000 | Two-tower ANN, collaborative filtering, rule-based | 30-50ms |
| **Pre-Ranking** | ~1,000 | ~200 | Lightweight DNN (~10M params) | 20-30ms |
| **Ranking** | ~200 | ~50 | Heavy DNN, multi-task (~100M+ params) | 50-100ms |
| **Re-Ranking** | ~50 | ~20-50 | Business rules, diversity, fairness | 10-20ms |

**Why stages?** You cannot score 100M items with a large neural network in real-time — it would take hours. Instead, each stage trades off **recall** (not missing good items) for **precision** (correctly ranking the remaining items). The cheap model in retrieval is designed for high recall; the expensive model in ranking is designed for high precision.

### Key Design Decisions Across the Pipeline

| Decision | Options | Trade-off |
|----------|---------|-----------|
| Retrieval method | Two-tower ANN, graph-based, collaborative filtering | Speed vs. quality |
| Ranking model | Gradient-boosted trees, deep neural network, hybrid | Interpretability vs. expressiveness |
| Multi-objective | Weighted sum, MMoE, PLE, constrained optimization | Simplicity vs. task isolation |
| Feature store | Redis (hot), DynamoDB (warm), S3 (cold) | Latency vs. cost |
| ANN index | FAISS, ScaNN, HNSW | Memory vs. speed vs. recall |
| Training cadence | Daily batch, hourly incremental, streaming | Freshness vs. cost |

## Where to Start

If you're new to recommendation system design, start with the **[Collaborative Filtering at Scale](collaborative-filtering-at-scale.md)** page. It covers the foundational concepts (matrix factorization, implicit feedback, sparsity) that underpin every other page.

Then proceed through the pages in this order for a progressive deepening of knowledge:

| Order | Page | Why This Order |
|-------|------|---------------|
| 1 | [Collaborative Filtering at Scale](collaborative-filtering-at-scale.md) | Foundation: matrix factorization, ALS, NCF |
| 2 | [Two-Tower Models](two-tower-models.md) | Core retrieval architecture used in every system |
| 3 | [Content-Based Recommendations](content-based-recommendations.md) | How to understand items (multi-modal features) |
| 4 | [Multi-Objective Ranking](multi-objective-ranking.md) | Balancing competing objectives (MMoE, PLE) |
| 5 | [Feed Ranking](feed-ranking.md) | Full pipeline in action (social media feed) |
| 6 | [Sequential Recommendations](sequential-recommendations.md) | Session-based models (SASRec, BERT4Rec) |
| 7 | [Cold-Start Strategies](cold-start-strategies.md) | Handling new users and items |
| 8 | [Generative Recommenders](generative-recommenders.md) | Generative models (TIGER, ActionToken) for retrieval |

## Reference Case Study

The full end-to-end case study at **[Design a Recommendation System](../case-studies/recommendation-system.md)** walks through a complete recommendation system for an e-commerce platform. It covers problem formulation, data, model, serving, evaluation, and edge cases in the format expected in a 30-minute system design interview.

Use the case study as a **template** — the structure (Problem → Data → Model → Serving → Evaluation → Edge Cases) applies to every recommendation interview question.

## Quick Reference: Common Interview Questions

| Question | Key Concepts | Relevant Page |
|----------|-------------|---------------|
| "Design Netflix recommendations" | Collaborative filtering, two-tower, multi-objective | [Collaborative Filtering](collaborative-filtering-at-scale.md), [Multi-Objective](multi-objective-ranking.md) |
| "Design TikTok's For You Page" | Content understanding, sequential models, fast feedback | [Content-Based](content-based-recommendations.md), [Sequential](sequential-recommendations.md) |
| "Design YouTube's ranking" | Two-stage (retrieval + ranking), multi-task learning | [Two-Tower](two-tower-models.md), [Multi-Objective](multi-objective-ranking.md) |
| "Design a social media feed" | Multi-stage pipeline, integrity, diversity | [Feed Ranking](feed-ranking.md) |
| "How do you handle new users?" | Onboarding, bandits, transfer learning | [Cold-Start](cold-start-strategies.md) |
| "How do you handle new items?" | Content features, exploration, editorial curation | [Cold-Start](cold-start-strategies.md) |
| "Design Spotify recommendations" | Audio features, session models, playlist generation | [Content-Based](content-based-recommendations.md), [Sequential](sequential-recommendations.md) |
| "How do you balance engagement and quality?" | Multi-objective ranking, integrity signals | [Multi-Objective](multi-objective-ranking.md), [Feed Ranking](feed-ranking.md) |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why are recommendation systems the single most common ML system design interview topic?", "options": ["They are the easiest to implement", "They touch every layer of the ML stack, require balancing competing objectives, have real scale constraints, and test both ML depth and systems depth", "They only require basic algorithms", "They are used only by social media companies"], "correct": 1, "explanation": "Recommendation systems are popular interview topics because they: (1) touch every layer of the ML stack (data pipelines, feature engineering, model architecture, serving infrastructure, evaluation, experimentation), (2) require balancing competing objectives (engagement vs. satisfaction, relevance vs. diversity, speed vs. accuracy), (3) have real scale constraints (millions of QPS, sub-second latency, billions of items), and (4) test both ML depth (model architecture, loss functions, training) and systems depth (serving, caching, indexing)."}, {"question": "Why do production recommendation systems use multiple stages instead of scoring all items with one model?", "options": ["Multiple stages are easier to debug", "You cannot score 100M items with a large neural network in real-time - each stage trades recall for precision, using cheap models for high recall in retrieval and expensive models for high precision in ranking", "Multiple stages look better in system diagrams", "It is a legacy architecture pattern"], "correct": 1, "explanation": "You cannot score 100M+ items with a large neural network in real-time — it would take hours. Instead, each stage trades off recall (not missing good items) for precision (correctly ranking remaining items). The cheap model in retrieval (e.g., two-tower ANN) is designed for high recall, filtering 100M items down to ~1,000 in 30-50ms. The expensive model in ranking (e.g., large multi-task DNN) is designed for high precision, carefully scoring the remaining items. This funnel architecture is the only way to achieve both quality and latency at scale."}, {"question": "What is the typical latency budget breakdown for a 4-stage recommendation pipeline?", "options": ["All stages get equal time", "Retrieval 30-50ms, Pre-Ranking 20-30ms, Ranking 50-100ms, Re-Ranking 10-20ms (total ~150-200ms)", "Ranking gets the most time since it is most important", "Only the retrieval stage has a latency budget"], "correct": 1, "explanation": "The typical latency budget is: Retrieval 30-50ms (ANN search over billions of items), Pre-Ranking 20-30ms (lightweight DNN scoring ~1,000 items), Ranking 50-100ms (heavy multi-task DNN scoring ~200 items), Re-Ranking 10-20ms (business rules, diversity). Total end-to-end latency is typically 150-200ms. Ranking gets the largest budget because it uses the most expensive model, but retrieval is also significant due to the scale of ANN search."}, {"question": "What is the recommended starting page for learning recommendation system design, and why?", "options": ["Two-Tower Models because they are most modern", "Collaborative Filtering at Scale because it covers foundational concepts (matrix factorization, implicit feedback, sparsity) that underpin every other page", "Feed Ranking because it shows the full pipeline", "Generative Recommenders because they are cutting-edge"], "correct": 1, "explanation": "Start with Collaborative Filtering at Scale because it covers the foundational concepts — matrix factorization, implicit feedback, sparsity — that underpin every other recommendation technique. Understanding how collaborative filtering works (learning user and item embeddings, handling sparse interactions, ALS vs. neural approaches) provides the conceptual foundation needed to understand modern architectures like two-tower models, which are essentially neural collaborative filtering at scale."}]'></div>
