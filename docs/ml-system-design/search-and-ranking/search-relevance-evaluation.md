---
title: "Search Relevance Evaluation"
tags:
  - ml-system-design
  - search-ranking
  - evaluation
  - "difficulty: intermediate"
last_reviewed: 2026-07
---
# Search Relevance Evaluation

!!! prerequisite "Before you read this"
    This page assumes familiarity with:

    - [System Design Framework](../framework/index.md)
    - [Learning to Rank](learning-to-rank.md)

???+ eli5 "🧸 Explain Like I'm 5"
    Search relevance evaluation answers "are we improving?" without just guessing from user clicks. You need human raters to judge whether result #1 actually answers the query, offline metrics (NDCG, MRR) to compare model versions quickly in development, and online A/B metrics to confirm improvements translate to real user satisfaction. Without this framework, a ranking change might look great in a notebook but actually hurt users — you'd never know until people started complaining.

## Problem Statement

Design a comprehensive evaluation framework for a search ranking system. The framework must cover offline metrics (for model development), online metrics (for production monitoring), and human evaluation (for quality assurance). It must detect relevance regressions within 24 hours and support rapid experimentation.

## Clarifying Questions to Ask

- **Primary metric**: What's the single metric we optimize? NDCG@10 is the industry standard, but some businesses optimize for revenue per query or conversion rate.
- **Graded vs. binary relevance**: Do we have graded relevance labels (0-4) or just binary (relevant/irrelevant)? Graded labels enable NDCG; binary limits you to precision/recall.
- **Evaluation cadence**: How often do we evaluate? Daily on a golden set? Per-deployment? Continuous online monitoring?
- **Experiment velocity**: How many concurrent A/B tests? Do we need interleaving for faster comparison?
- **Labeling budget**: How many human judgments can we afford per week? This constrains the golden set size.

## Evaluation Framework Overview

```mermaid
graph TD
    A[Evaluation Framework] --> B[Offline Metrics]
    A --> C[Online Metrics]
    A --> D[Human Evaluation]

    B --> B1[NDCG@K]
    B --> B2[MAP / MRR]
    B --> B3[Precision@K / Recall@K]

    C --> C1[CTR]
    C --> C2[Reformulation Rate]
    C --> C3[Pogo-sticking]
    C --> C4[Session Success]

    D --> D1[Side-by-Side Evaluation]
    D --> D2[Graded Relevance Judgments]
    D --> D3[LLM-as-Judge]

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Step 1: Offline Metrics

### Normalized Discounted Cumulative Gain (NDCG)

The gold standard for ranking evaluation with graded relevance.

**DCG (Discounted Cumulative Gain)**:

```text
DCG@K = Σ_{i=1}^{K} (2^{rel_i} - 1) / log2(i + 1)
```

**NDCG@K**:

```text
NDCG@K = DCG@K / IDCG@K
```

Where IDCG is the DCG of the ideal ranking (sorted by relevance).

**Example**:

| Position | Relevance | DCG Contribution | Cumulative DCG |
|----------|-----------|-----------------|----------------|
| 1 | 3 (highly relevant) | (2³-1)/log2(2) = 7.0 | 7.0 |
| 2 | 1 (marginally relevant) | (2¹-1)/log2(3) = 0.63 | 7.63 |
| 3 | 4 (perfect) | (2⁴-1)/log2(4) = 7.5 | 15.13 |

If the ideal ranking puts relevance-4 first, then-3, then-1:

IDCG@3 = 15.0 + 7.0 + 0.63 = 22.63

NDCG@3 = 15.13 / 22.63 = 0.669

**Why NDCG over other metrics**:
- Handles graded relevance (not just binary)
- Position-aware (top positions matter more)
- Normalized (0-1 scale, comparable across queries)
- Industry standard (Google, Bing, LinkedIn all use it)

### Mean Reciprocal Rank (MRR)

Measures how quickly the user finds the first relevant result.

```text
MRR = (1/|Q|) × Σ 1/rank_i
```

Where `rank_i` is the position of the first relevant result for query i.

| Query | First Relevant at Position | Reciprocal Rank |
|-------|---------------------------|-----------------|
| Q1 | 1 | 1.0 |
| Q2 | 3 | 0.33 |
| Q3 | 5 | 0.2 |
| **MRR** | — | **0.51** |

**When to use MRR**: When there's a single correct answer (navigational search, question answering). Less useful for broad informational queries with multiple relevant results.

### Mean Average Precision (MAP)

Average precision across all queries, considering the full ranking.

```text
AP@K = (1/min(K, R)) × Σ_{i=1}^{K} Precision@i × rel_i
```

Where R is the total number of relevant documents.

**Example** (binary relevance, 3 relevant docs):

| Position | Relevant? | Precision@i |
|----------|-----------|-------------|
| 1 | Yes | 1/1 = 1.0 |
| 2 | No | — |
| 3 | Yes | 2/3 = 0.67 |
| 4 | No | — |
| 5 | Yes | 3/5 = 0.6 |

AP = (1.0 + 0.67 + 0.6) / 3 = 0.756

### Precision@K and Recall@K

```text
Precision@K = (relevant docs in top-K) / K
Recall@K = (relevant docs in top-K) / (total relevant docs)
```

| Metric | Use Case | Typical Target |
|--------|----------|---------------|
| Precision@5 | "Are the top results relevant?" | >0.6 |
| Precision@10 | "First page quality" | >0.5 |
| Recall@100 | "Did retrieval find most relevant docs?" | >0.9 |
| Recall@1000 | "Retrieval completeness" | >0.98 |

### Metric Comparison

| Metric | Graded Relevance | Position-Aware | Best For |
|--------|-----------------|---------------|----------|
| NDCG@K | Yes | Yes | General ranking evaluation |
| MRR | No (first relevant) | Yes (position of first) | Navigational search |
| MAP | No (binary) | Yes | Binary relevance tasks |
| Precision@K | No (binary) | Partial | User-facing quality |
| Recall@K | No (binary) | No | Retrieval completeness |
| ERR | Yes | Yes | User satisfaction modeling |

### Expected Reciprocal Rank (ERR)

Models the probability that a user stops at each position:

```text
ERR = Σ_{i=1}^{K} (1/i) × Π_{j=1}^{i-1} (1 - R_j) × R_i
```

Where `R_i = (2^{rel_i} - 1) / 2^{max_rel}` is the probability of being satisfied at position i.

**Advantage over NDCG**: Models the cascade behavior — if the user finds a perfect result at position 1, they don't look at positions 2-10. NDCG doesn't capture this.

## Step 2: Graded Relevance Labels

### Relevance Scale

| Grade | Label | Description | Example |
|-------|-------|-------------|---------|
| 0 | Bad | Irrelevant, wrong product | Query: "running shoes", Result: laptop |
| 1 | Fair | Tangentially related | Query: "running shoes", Result: running socks |
| 2 | Good | Relevant but not ideal | Query: "running shoes", Result: running shoes wrong brand |
| 3 | Excellent | Highly relevant | Query: "running shoes", Result: good running shoes |
| 4 | Perfect | Exactly what the user wants | Query: "Nike Air Max 90", Result: Nike Air Max 90 |

### Labeling Pipeline

```mermaid
graph LR
    A[Query-Doc Pairs] --> B[Sampling Strategy]
    B --> C[Human Raters<br/>3 raters per pair]
    C --> D[Agreement Check<br/>Majority vote or avg]
    D --> E[Golden Set<br/>~10K query-doc pairs]
    E --> F[Offline Evaluation]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Sampling Strategy for Labels

| Strategy | Purpose | Sample Size |
|----------|---------|------------|
| Head queries | Evaluate popular queries | 2K queries × 10 docs |
| Tail queries | Evaluate long-tail | 5K queries × 5 docs |
| Random from click logs | General evaluation | 3K queries × 10 docs |
| Regression-prone queries | Catch model regressions | 1K queries × 10 docs |

## Step 3: Online Metrics

### Click-Through Rate (CTR)

```text
CTR = clicks / impressions
```

| Segment | Typical CTR | Interpretation |
|---------|------------|---------------|
| Position 1 | 25-35% | Baseline |
| Position 2 | 15-20% | ~60% of position 1 |
| Position 3 | 10-15% | ~40% of position 1 |
| Position 10 | 2-3% | ~10% of position 1 |

**Caution**: Raw CTR is confounded by position bias. Use position-debiased CTR for model evaluation.

### Query Reformulation Rate

```text
Reformulation rate = queries followed by a reformulation / total queries
```

| Reformulation Type | Signal | Example |
|-------------------|--------|---------|
| Broadening | Original was too specific | "nike air max 90 red size 10" → "nike air max 90" |
| Narrowing | Original was too broad | "shoes" → "running shoes" |
| Spelling correction | Original had typo | "adiddas shoes" → "adidas shoes" |
| Intent change | Original didn't satisfy | "best laptops" → "macbook pro 14" |

**Target**: Reformulation rate < 20%. High reformulation suggests poor first-result relevance.

### Pogo-Sticking

Pogo-sticking: user clicks a result, quickly returns to search results, and clicks a different result.

```text
Pogo-sticking rate = sessions with back-and-click-different / total sessions
```

| Signal | Meaning |
|--------|---------|
| Low pogo-sticking (<5%) | Results are satisfying |
| Medium pogo-sticking (5-15%) | Some results are misleading |
| High pogo-sticking (>15%) | Title/snippet misleading, or relevance poor |

**Caution**: Pogo-sticking can also mean the user found partial information and wants to compare. Not always a negative signal.

### Session Success Rate

```text
Session success = sessions with a conversion event / total sessions
```

| Conversion Event | Domain |
|-----------------|--------|
| Purchase | E-commerce |
| Click + dwell > 30s | Web search |
| Add to cart | E-commerce |
| Watch > 50% | Video search |
| Read > 60s | News search |

### Online Metrics Dashboard

| Metric | Good | Warning | Bad |
|--------|------|---------|-----|
| CTR (position-debiased) | >15% | 10-15% | <10% |
| Reformulation rate | <15% | 15-25% | >25% |
| Pogo-sticking rate | <5% | 5-15% | >15% |
| Zero-result rate | <2% | 2-5% | >5% |
| Session success rate | >30% | 20-30% | <20% |
| Time to first click | <5s | 5-10s | >10s |

## Step 4: Human Evaluation

### Side-by-Side Evaluation

Show raters two ranking lists (A and B) for the same query and ask which is better.

| Method | Description | Sample Size | Speed |
|--------|-------------|------------|-------|
| Side-by-side | Rater sees two full result pages | 500-1K queries | Slow |
| Best-of-N | Rater picks the best from N options | 200-500 queries | Medium |
| Likert scale | Rater scores each result page independently | 1K-2K queries | Fast |

**Statistical test**: Use a paired t-test or Wilcoxon signed-rank test on the preference counts. Need ~500 queries for 80% power to detect a 5% preference difference.

### Interleaving Experiments

Interleaving merges two rankings into a single result page and measures which ranker's results get more clicks.

#### Team-Draft Interleaving

```text
Algorithm:
1. Randomly decide which ranker goes first
2. For each position:
   a. If ranker A's top unplaced result is not yet in the list, place it
   b. Otherwise, place ranker B's top unplaced result
   c. Alternate which ranker gets priority (team draft)

Credit: Each click is credited to the ranker that contributed that result
Winner: Ranker with more credited clicks
```

| Method | Sample Size Needed | Sensitivity | Bias |
|--------|-------------------|-------------|------|
| A/B test | 100K+ sessions | Low | Unbiased |
| Team-Draft interleaving | 10K+ sessions | High (~10x more sensitive) | Slight position bias |
| Probabilistic interleaving | 10K+ sessions | High | Unbiased |

**Interview tip**: Interleaving is 10x more sensitive than A/B testing for ranking comparisons. Use it for rapid iteration; use A/B testing for final validation.

## Step 5: LLM-as-Judge for Relevance

### Approach

Use a large language model to judge query-document relevance, replacing or augmenting human raters.

```text
Prompt: "Rate the relevance of this search result for the given query on a scale of 0-4.

Query: best wireless headphones for gym
Result: Sony WH-1000XM5 Wireless Noise Cancelling Headphones
Rating:"

LLM output: "3 (Excellent) - These are high-quality wireless headphones,
though they're over-ear and may not be ideal for gym use."
```

### LLM-as-Judge Calibration

| Comparison | Correlation with Human | Cost | Speed |
|-----------|----------------------|------|-------|
| GPT-4 vs. human raters | 0.85-0.90 | $0.01/pair | 1000 pairs/hour |
| Claude vs. human raters | 0.85-0.90 | $0.01/pair | 1000 pairs/hour |
| Fine-tuned small model vs. human | 0.80-0.85 | $0.001/pair | 10K pairs/hour |
| Human vs. human (inter-annotator) | 0.75-0.85 | $0.50/pair | 50 pairs/hour |

**Surprising finding**: LLM judges often correlate with human judgments as well as humans correlate with each other (inter-annotator agreement).

### LLM Evaluation Pipeline

```mermaid
graph LR
    A[Query-Doc Pairs] --> B[LLM Judge<br/>GPT-4 / Claude]
    B --> C[Relevance Score 0-4]
    C --> D[Aggregate with Human Labels]
    D --> E[Evaluation Metric<br/>NDCG@10]
    F[Human Raters<br/>10% sample] --> D

linkStyle default stroke:#888,stroke-width:1.5px;
```

### When to Use LLM-as-Judge

| Use Case | LLM Judge? | Human Raters? |
|----------|-----------|---------------|
| Daily regression detection | Yes (full set) | No |
| Model comparison (A vs. B) | Yes (full set) | 10% spot check |
| Golden set calibration | No | Yes (full set) |
| Edge case adjudication | Yes (initial) | Yes (final) |
| New domain / new intent type | No | Yes (full set) |

## Step 6: Evaluation at Scale

### Evaluation Pipeline Architecture

```mermaid
graph TD
    A[Click Logs Stream] --> B[Click Processor]
    B --> C[Online Metrics Dashboard<br/>Real-time]

    D[Golden Set<br/>10K labeled pairs] --> E[Offline Evaluator<br/>NDCG, MAP, MRR]
    F[Model Predictions] --> E

    G[Interleaving Service] --> H[Live Traffic]
    H --> I[Interleaving Results]

    J[LLM Judge Pool] --> K[Batch Relevance Scoring]
    K --> L[Relevance Dashboard]

    E --> M[Regression Detector]
    C --> M
    I --> M
    L --> M
    M --> N[Alert System]

linkStyle default stroke:#888,stroke-width:1.5px;
```

### Regression Detection

| Check | Frequency | Alert Threshold |
|-------|-----------|----------------|
| NDCG@10 on golden set | Daily | Drop > 0.5% |
| CTR (position-debiased) | Hourly | Drop > 5% |
| Zero-result rate | Real-time | Increase > 1% |
| Reformulation rate | Daily | Increase > 3% |
| P99 latency | Real-time | Increase > 50ms |

### Experiment Tracking

| Field | Description |
|-------|-------------|
| Experiment ID | Unique identifier |
| Model version | Hash of model weights + features |
| Traffic percentage | % of users in experiment |
| Start date | When experiment began |
| Primary metric | NDCG@10 (offline), CTR (online) |
| Secondary metrics | MRR, reformulation rate, session success |
| Statistical significance | p-value, confidence interval |
| Decision | Ship / don't ship / extend |

## Common Mistakes

1. **Optimizing for a single metric**: NDCG@10 can improve while CTR drops (e.g., more relevant but less "clickable" titles). Monitor a basket of metrics.
2. **Ignoring position bias in online metrics**: Raw CTR differences between rankers reflect position bias, not relevance. Use interleaving or position-debiased CTR.
3. **Stale golden sets**: User behavior and content change. A golden set from 6 months ago may not reflect current relevance expectations. Refresh quarterly.
4. **Not segmenting by query type**: Overall NDCG can improve while navigational queries degrade. Always evaluate per intent segment.
5. **Over-relying on LLM judges**: LLMs can have systematic biases (preference for longer text, certain formatting). Calibrate against human labels regularly.

## Interview Angle

**Time allocation (30 min)**:

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Framework overview | Offline + online + human evaluation |
| 3-8 min | Offline metrics | NDCG@10 (primary), MRR, MAP, ERR |
| 8-12 min | Graded relevance | 0-4 scale, labeling pipeline, sampling |
| 12-16 min | Online metrics | CTR, reformulation, pogo-sticking, session success |
| 16-20 min | Interleaving | Team-Draft, 10x sensitivity vs. A/B |
| 20-24 min | LLM-as-judge | Calibration, cost, when to use |
| 24-27 min | Regression detection | Golden set monitoring, alerting |
| 27-30 min | Experiment infrastructure | Tracking, segmentation, statistical rigor |

**What interviewers look for**:
- Can explain NDCG intuitively (graded relevance × position discount)
- Understands the difference between offline and online metrics
- Knows interleaving as a faster alternative to A/B testing
- Awareness of position bias and how to handle it
- Practical approach to evaluation at scale (golden sets, regression detection)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is NDCG@K preferred over precision@K for evaluating search ranking quality?", "options": ["NDCG is simpler to compute", "NDCG handles graded relevance labels and is position-aware, discounting lower-ranked results, while precision@K treats all positions equally with binary relevance", "NDCG always produces higher scores than precision", "Precision@K cannot be used with multiple queries"], "correct": 1, "explanation": "NDCG uses graded relevance (0-4 scale) and a logarithmic position discount so that a relevant result at position 1 contributes more than at position 10. Precision@K only uses binary relevance and treats all top-K positions equally, losing important information about ranking quality."}, {"question": "What is interleaving and why is it 10x more sensitive than A/B testing for ranking comparisons?", "options": ["Interleaving uses larger sample sizes", "Interleaving merges two rankings into a single result page so users directly compare both rankers through their clicks, eliminating between-user variance", "Interleaving has no statistical bias", "Interleaving tests are faster to set up than A/B tests"], "correct": 1, "explanation": "In interleaving (e.g., Team-Draft), both rankers contribute results to the same page, and each click is credited to the contributing ranker. Since the same user sees both rankings, user-level variance is eliminated, making the comparison ~10x more sensitive than A/B testing where different users see different rankings."}, {"question": "How can LLM-as-judge be used effectively for search relevance evaluation?", "options": ["LLM judges should completely replace human raters", "LLMs can score daily regression detection on the full golden set while humans provide 10% spot-check calibration, since LLM judgments correlate with humans as well as humans correlate with each other", "LLM judges are only useful for binary relevance", "LLM evaluation is too expensive for production use"], "correct": 1, "explanation": "Surprisingly, LLM judges often correlate with human judgments (0.85-0.90) as well as humans correlate with each other (0.75-0.85). This makes them practical for high-volume daily evaluation while humans focus on calibration sets, edge cases, and new domains where LLMs may have systematic biases."}, {"question": "What is pogo-sticking and what does a high pogo-sticking rate indicate about search quality?", "options": ["Pogo-sticking means users bookmark many results", "Pogo-sticking is when users click a result, quickly return to search results, and click a different result, indicating the title/snippet was misleading or relevance was poor", "Pogo-sticking is a positive engagement signal", "Pogo-sticking only occurs on mobile devices"], "correct": 1, "explanation": "A high pogo-sticking rate (>15%) suggests that result titles and snippets are misleading users about the content, or that relevance is poor enough that users immediately return to try other results. However, it can also indicate comparison shopping, so context matters."}, {"question": "Why should the golden set for search evaluation be refreshed quarterly?", "options": ["Human raters need variety", "User behavior, content, and relevance expectations shift over time, so a golden set from 6 months ago may not reflect current quality expectations and can miss emerging regressions", "Golden sets degrade in storage", "Quarterly refreshes are mandated by regulations"], "correct": 1, "explanation": "User behavior shifts seasonally, new content categories emerge, and relevance expectations evolve. A stale golden set can fail to detect regressions in new query patterns or may flag acceptable changes as regressions. Regular refreshes ensure the evaluation set reflects current user needs."}]'></div>
