---
title: "Learning to Rank (LTR)"
tags:
  - ml-system-design
  - search-ranking
  - learning-to-rank
  - "difficulty: advanced"
last_reviewed: 2026-07
---
# Learning to Rank (LTR)

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Search Relevance Evaluation](search-relevance-evaluation.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Learning to rank takes 1,000 candidate results from retrieval and puts them in the best order using an ML model trained on user clicks. The model considers hundreds of signals — query-document similarity, document freshness, user's purchase history, price — and learns which combinations lead to satisfied users. The engineering challenge is scoring 1,000 documents within 10 milliseconds so the search feels instant to users.

## Problem Statement

Design the ranking layer for a search system that takes ~1,000 candidate documents retrieved by the retrieval stage and produces a final ranked list. The model must optimize for user satisfaction (measured by NDCG@10), handle 500+ features, and score 1,000 documents within 10ms.

## Clarifying Questions to Ask

- **Pointwise vs. listwise**: Are we optimizing individual document scores or the full ranking? Listwise (LambdaMART) directly optimizes NDCG — prefer this.
- **Feature set**: How many features? Tabular (BM25 scores, counts) vs. text (query-document interaction)? This determines whether tree-based or neural models are better.
- **Training labels**: Implicit (clicks) vs. explicit (human judgments)? Implicit labels have position bias — how do we handle that?
- **Inference latency**: What's the budget? LambdaMART scores 1,000 docs in ~1ms. A cross-encoder reranker takes 50ms+ for 50 docs.
- **Online learning**: Do we need real-time model updates, or is daily retraining sufficient?

## The Three LTR Paradigms

```mermaid
graph TD
    A[Learning to Rank] --> B[Pointwise]
    A --> C[Pairwise]
    A --> D[Listwise]

    B --> B1[Regression / Classification<br/>Each doc scored independently]
    B --> B2[MSE / Cross-entropy loss]

    C --> C1[RankNet<br/>Optimize pairwise preference]
    C --> C2[LambdaRank<br/>Weight pairs by NDCG change]
    C --> C3[LambdaMART<br/>GBDT + Lambda gradients]

    D --> D1[ListNet<br/>Permutation probability]
    D --> D2[SoftRank<br/>Differentiable NDCG]
    D --> D3[ApproxNDCG<br/>Direct NDCG optimization]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Pointwise Approach

Treat ranking as regression or classification. Each (query, document) pair gets an independent relevance score.

| Aspect | Detail |
|--------|--------|
| Model | Any regressor/classifier (linear, GBDT, neural) |
| Loss | MSE for regression, cross-entropy for classification |
| Output | Relevance score per document |
| Weakness | Doesn't directly optimize ranking — a doc scored 0.9 vs 0.8 may not change NDCG if both are in top-10 |

**When to use**: Simple baselines, when you have graded relevance labels and the ranking loss is not critical.

### Pairwise Approach

Model the relative preference between document pairs. If doc A should rank above doc B, the model learns `score(A) > score(B)`.

#### RankNet (Microsoft, 2005)

- Train a neural network to minimize the cross-entropy of pairwise preferences.
- Loss: `L = -P_ij * log(sigmoid(s_i - s_j))` where `P_ij = 1` if doc i should rank above doc j.
- **Problem**: All pairs weighted equally. Swapping positions 1↔2 matters more than 99↔100, but RankNet treats them the same.

#### LambdaRank (Microsoft, 2006)

- Extends RankNet by weighting each gradient by the **change in NDCG** from swapping the pair.
- `λ_ij = |ΔNDCG| * σ(s_i - s_j)` — pairs that affect NDCG more get larger gradients.
- **Key insight**: You don't need to differentiate NDCG directly. Just scale the RankNet gradient by the NDCG change. Simple and effective.

#### LambdaMART (Microsoft, 2010) — The Industry Workhorse

Combines LambdaRank gradients with MART (Multiple Additive Regression Trees — gradient-boosted decision trees).

| Property | Detail |
|----------|--------|
| Base model | Gradient-boosted decision trees (XGBoost/LightGBM) |
| Gradient | LambdaRank gradient (NDCG-weighted pairwise) |
| Trees | 500-3,000 trees, depth 6-10 |
| Features | 100-1,000+ tabular features |
| Inference | ~1ms for 1,000 documents |
| Training | ~1-2 hours on 10B examples (distributed) |

**Why LambdaMART dominates**:
- Directly optimizes NDCG (not a proxy metric)
- Handles tabular features natively (no feature engineering for tree splits)
- Fast inference (critical for real-time search)
- Interpretable (feature importances, SHAP values)
- Robust with limited training data (vs. neural models)
- Battle-tested at Bing, Google, LinkedIn, Airbnb

**Interview tip**: LambdaMART is the answer interviewers expect when they ask "what model would you use for ranking?" Know why: fast inference, NDCG optimization, tabular feature handling. Then discuss when you'd move to neural.

### Listwise Approach

Optimize the entire ranked list directly rather than individual pairs.

| Method | Year | Approach |
|--------|------|----------|
| ListNet | 2007 | Model permutation probability via Plackett-Luce |
| SoftRank | 2008 | Smooth NDCG with score distributions |
| ApproxNDCG | 2010 | Differentiable approximation of NDCG |
| LambdaMART | 2010 | Implicit listwise via lambda gradients (most practical) |

## Deep Ranking Models

### Neural LTR Architectures

| Architecture | Input | Parameters | Latency (1K docs) | Use Case |
|-------------|-------|-----------|-------------------|----------|
| LambdaMART | Tabular features | ~100MB | ~1ms | Primary ranker |
| MLP Ranker | Tabular features | ~10M | ~5ms | When features are dense |
| Cross-Encoder | (query, doc) text pair | 335M | ~50ms (50 docs) | Reranker for top-50 |
| BERT-LTR | (query, doc) text + features | 335M | ~100ms (50 docs) | High-value queries only |
| Listwise Transformer | All candidates jointly | 110M | ~200ms | Research, not production |

### Cross-Encoder Rerankers

The cross-encoder jointly processes `[CLS] query [SEP] document [SEP]` through all transformer layers. The `[CLS]` token representation produces the relevance score.

```mermaid
graph LR
    A["Query: wireless headphones"] --> B[Tokenizer]
    C["Doc: Sony WH-1000XM5..."] --> B
    B --> D[CLS query SEP doc SEP]
    D --> E[BERT / MiniLM<br/>12-24 layers]
    E --> F[CLS embedding]
    F --> G[Linear head]
    G --> H["Relevance score: 0.94"]

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Why cross-encoders are more accurate**: Full attention between every query token and every document token. Bi-encoders can only compare pre-computed representations — they miss token-level interactions.

**Why cross-encoders are slow**: Must run the full transformer for each (query, document) pair. For 1,000 candidates = 1,000 forward passes. Solution: use only for reranking top-50 from LambdaMART.

### Two-Stage Ranking Pipeline

```text
Stage 1: LambdaMART (1,000 → 50)
  - 500+ features: BM25, document quality, freshness, engagement
  - ~5ms for 1,000 documents
  - Optimizes NDCG@10 directly

Stage 2: Cross-encoder reranker (50 → final ranking)
  - Input: (query, document_title + snippet)
  - Model: MiniLM-L6 (22M params) or DeBERTa-v3-base (86M params)
  - ~20ms for 50 documents
  - Captures semantic relevance beyond features

Total: ~25ms for ranking stage
```

## Feature Engineering for LTR

### Feature Categories

| Category | Examples | Count |
|----------|---------|-------|
| **Text matching** | BM25 score, TF-IDF cosine, query term coverage in title/description, field-level BM25 (title 3x weight) | 20-30 |
| **Document quality** | Average rating, review count, seller score, return rate, listing completeness | 15-20 |
| **Engagement** | Historical CTR, position-debiased CTR, add-to-cart rate, conversion rate | 10-15 |
| **Freshness** | Document age, time since last update, freshness decay | 5-10 |
| **Query features** | Query frequency, query length, intent category, query embedding | 10-15 |
| **Personalization** | User category affinity, brand preference, price range, history overlap | 20-30 |
| **Semantic** | Cross-encoder score, bi-encoder similarity, embedding cosine | 3-5 |

### Feature Importance (Typical LambdaMART)

| Rank | Feature | Importance |
|------|---------|-----------|
| 1 | BM25 title score | 15% |
| 2 | Cross-encoder relevance | 12% |
| 3 | Historical CTR (position-debiased) | 10% |
| 4 | Document quality score | 8% |
| 5 | BM25 description score | 7% |
| 6 | Query-document embedding similarity | 6% |
| 7 | Freshness decay | 5% |
| 8 | Review count (log) | 4% |

## Position Bias and Click Models

### The Problem

Users click higher-ranked results regardless of relevance. A result at position 1 gets 30% CTR; the same result at position 5 gets 5% CTR. Training on raw clicks teaches the model to replicate position bias, not learn relevance.

### Click Models

```mermaid
graph TD
    A[Click Models] --> B[Cascade Model]
    A --> C[Examination Model]
    A --> D[Position-Based Model]

    B --> B1[User scans top-to-bottom<br/>Clicks first relevant result]
    C --> C1[P click = P examine × P relevant<br/>P examine depends on position]
    D --> D2[P click = P attract × P examine<br/>Both learned from data]

linkStyle default stroke:#888,stroke-width:1.5px;
```

| Model | Assumption | Parameters |
|-------|-----------|------------|
| **Cascade** | User examines all results top-to-bottom, clicks first relevant one | None (deterministic) |
| **Examination** | P(click) = P(examine at pos) × P(relevant) | Per-position examination probability |
| **Position-Based** | P(click) = P(attract) × P(examine at pos) | Per-position + per-document parameters |

### Inverse Propensity Weighting (IPW)

Debias click labels by upweighting clicks on lower positions:

```text
debiased_label = click / P(examine at position)

Example:
  - Position 1 examination prob: 0.9
  - Position 5 examination prob: 0.3
  - Click at position 1: weight = 1/0.9 = 1.11
  - Click at position 5: weight = 1/0.3 = 3.33
```

This corrects for the fact that a click at position 5 is stronger evidence of relevance than a click at position 1.

### Skip-Above / Skip-Next

Alternative to IPW for generating pairwise training data:

- **Skip-above**: If user clicked result at position 5, all results above (positions 1-4) were "skipped" — they should rank below position 5.
- **Skip-next**: If user clicked result at position 3 after seeing positions 1-2, then doc 3 > doc 2 (and doc 1 if they didn't click it).

**Interview tip**: Position debiasing is a favorite deep-dive topic. Be ready to explain IPW and skip-above/skip-next, and discuss when each works better.

## Real-World LTR Deployments

| Company | Model | Features | Retraining |
|---------|-------|----------|-----------|
| **Bing** | LambdaMART → Neural ranker | 1,000+ features | Daily |
| **Google Search** | Two-tower → cross-encoder | Text + engagement | Continuous |
| **LinkedIn** | LambdaMART + neural ensemble | 500+ features | Daily |
| **Airbnb** | LambdaMART | 100+ features (booking-focused) | Weekly |
| **Spotify** | LambdaMART for search, neural for recommendations | Engagement + audio features | Daily |
| **Etsy** | LambdaMART + cross-encoder reranker | Listing quality + engagement | Daily |

## Common Mistakes

1. **Training on raw clicks without position debiasing**: The #1 mistake. The model learns to rank popular-position results, not relevant results. Always apply IPW or skip-above.
2. **Too few features**: A model with only BM25 scores can't learn quality signals. Feature engineering (engagement, freshness, quality) is where most ranking improvement comes from.
3. **Using neural models when LambdaMART suffices**: Cross-encoders are 50x slower. Unless you have >10M labeled pairs and semantic matching is critical, LambdaMART + good features wins.
4. **Not evaluating per-query-segment**: Overall NDCG can improve while head queries degrade (or vice versa). Always segment by query frequency, length, and intent.
5. **Stale training data**: User behavior shifts seasonally. A model trained on December holiday data will rank gift items too highly in July. Retrain at least weekly.

## Interview Angle

**Time allocation (30 min)**:

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem framing | 1K candidates, 500+ features, optimize NDCG@10 |
| 3-8 min | LTR paradigms | Pointwise/pairwise/listwise, why LambdaMART dominates |
| 8-12 min | LambdaMART deep-dive | GBDT + lambda gradients, NDCG optimization, ~1ms inference |
| 12-16 min | Feature engineering | Text matching, quality, engagement, freshness |
| 16-20 min | Position bias | Click models, IPW, skip-above/skip-next |
| 20-24 min | Neural reranking | Cross-encoder for top-50, two-stage pipeline |
| 24-28 min | Training pipeline | Click logs, daily retrain, A/B testing |
| 28-30 min | Edge cases | Cold-start docs, query segments, failure fallback |

**What interviewers look for**:
- Clear understanding of why listwise > pairwise > pointwise
- Can explain LambdaMART's gradient mechanism
- Knows the feature engineering playbook
- Understands position bias and how to debias
- Can reason about when to add neural reranking on top of trees

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is LambdaMART considered the industry workhorse for search ranking?", "options": ["It is the simplest LTR model to implement", "It directly optimizes NDCG via lambda gradients, handles tabular features natively, has fast inference (~1ms), and is interpretable through feature importances", "It requires no feature engineering", "It is the only model that can handle graded relevance"], "correct": 1, "explanation": "LambdaMART combines gradient-boosted decision trees with NDCG-weighted pairwise gradients. It handles tabular features without special engineering, scores 1000 documents in ~1ms, provides feature importance for interpretability, and directly optimizes the metric that matters for ranking quality."}, {"question": "What is the primary problem with training a ranking model on raw click data without position debiasing?", "options": ["Click data is too sparse to be useful", "Users click higher-ranked results regardless of relevance, so the model learns to replicate position bias rather than learn actual relevance", "Click data is always noisy and should be discarded", "Position debiasing is only needed for binary relevance"], "correct": 1, "explanation": "A result at position 1 gets ~30% CTR while the same result at position 5 gets ~5% CTR regardless of relevance. Training on raw clicks teaches the model to predict position, not relevance. Inverse propensity weighting (IPW) corrects this by upweighting clicks on lower positions where examination probability is lower."}, {"question": "What is the difference between pointwise, pairwise, and listwise LTR approaches?", "options": ["They differ only in computational cost", "Pointwise scores each document independently, pairwise models relative preferences between document pairs, and listwise directly optimizes the entire ranked list metric like NDCG", "Pointwise is always the most accurate", "Listwise approaches cannot use gradient-boosted trees"], "correct": 1, "explanation": "Pointwise treats ranking as regression (ignores ranking position), pairwise learns which document should rank higher (RankNet), and listwise directly optimizes the ranking metric (LambdaMART uses listwise lambda gradients). Listwise approaches are generally superior because they optimize the actual evaluation metric."}, {"question": "Why is a two-stage ranking pipeline with LambdaMART followed by a cross-encoder reranker preferred over a single model?", "options": ["Two models are always better than one", "LambdaMART efficiently filters 1000 candidates to 50 with tabular features in ~5ms, then the cross-encoder captures fine-grained semantic relevance for the final ranking in ~20ms", "Cross-encoders are too slow to score all 1000 candidates", "LambdaMART cannot handle text features"], "correct": 1, "explanation": "LambdaMART scores 1000 documents in ~5ms using tabular features (BM25, engagement, quality). Cross-encoder rerankers process each (query, document) pair through a full transformer (~50ms for 50 docs), capturing semantic relevance that features miss. The two-stage approach balances latency and quality."}, {"question": "What is the skip-above/skip-next technique for generating pairwise training data from click logs?", "options": ["It skips training examples with low confidence", "If a user clicks result at position 5, all results above (positions 1-4) that were skipped should rank below the clicked result", "It removes duplicate training examples", "It skips negative examples during training"], "correct": 1, "explanation": "Skip-above infers that if a user examined but did not click results at positions 1-4, then clicked at position 5, the clicked document is more relevant than all skipped documents. This generates pairwise training data (doc5 > doc1, doc5 > doc2, etc.) that is naturally position-debiased."}]'></div>
