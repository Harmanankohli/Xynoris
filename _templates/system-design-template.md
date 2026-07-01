---
title: "Design a [System Name]"
tags:
  - system-design
  - "difficulty: hard"
  - "companies: google, meta, amazon"
---

# Design a [System Name]

## Problem Statement

!!! quote "Interviewer Prompt"
    "Design an ML-powered [system] that [does what] for [whom]. The system should handle [scale] and optimize for [metric]."

## Clarifying Questions to Ask

Before diving into the design, clarify these with the interviewer:

1. **Scale:** What's the expected QPS? How many users/items?
2. **Latency:** What's the acceptable response time? (real-time: <100ms, near-real-time: <1s, batch: minutes)
3. **Data:** What data is available? How fresh does it need to be?
4. **Metrics:** What are we optimizing for? (accuracy, revenue, engagement, etc.)
5. **Constraints:** Any specific model requirements, infrastructure constraints, or regulatory requirements?

## High-Level Architecture

```mermaid
graph TB
    subgraph "Data Layer"
        A[Data Sources] --> B[Data Pipeline]
        B --> C[Feature Store]
    end

    subgraph "Model Layer"
        C --> D[Training Pipeline]
        D --> E[Model Registry]
        E --> F[Model Server]
    end

    subgraph "Serving Layer"
        G[API Gateway] --> F
        F --> H[Response]
    end

    subgraph "Monitoring"
        I[Metrics Collector] --> J[Alerting]
        I --> K[Dashboard]
    end
```

## Step 1: Problem Formulation

### ML Problem Framing

- **Type:** [Classification / Regression / Ranking / Generation]
- **Objective:** [What we're predicting]
- **Target Variable:** [Definition]
- **Features:** [High-level feature categories]

### Offline Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| AUC-ROC | Area under ROC curve | >0.85 |
| Precision@K | Precision at top K | >0.7 |

### Online Metrics

| Metric | Definition | Target |
|--------|-----------|--------|
| CTR | Click-through rate | Baseline + 5% |
| Latency | P99 response time | <100ms |

## Step 2: Data

### Data Sources

| Source | Type | Volume | Freshness |
|--------|------|--------|-----------|
| User logs | Clickstream | 1B events/day | Real-time |
| Item catalog | Structured | 10M items | Daily |

### Label Engineering

- **Positive signal:** [What constitutes a positive example]
- **Negative signal:** [What constitutes a negative example]
- **Implicit vs. explicit:** [Which signals we use]

### Feature Engineering

| Feature | Type | Description |
|---------|------|-------------|
| user_age | Numerical | User's age |
| item_category | Categorical | Item category |
| user_item_history | Sequence | Interaction history |

## Step 3: Model

### Model Selection

| Model | Pros | Cons | Verdict |
|-------|------|------|---------|
| Logistic Regression | Fast, interpretable | Limited capacity | Baseline |
| Deep Neural Network | High capacity | Slow training | Production |
| [Specific Model] | [Pros] | [Cons] | [Decision] |

### Architecture

```mermaid
graph LR
    A[Input Features] --> B[Embedding Layer]
    B --> C[Dense Layers]
    C --> D[Output Layer]
```

### Training Strategy

- **Data split:** Train 80%, Val 10%, Test 10%
- **Training frequency:** [Daily / hourly / continuous]
- **Loss function:** [Choice and why]
- **Optimization:** [Adam, SGD, etc.]

## Step 4: Serving & Inference

### Architecture Choice

- **Online serving:** [Real-time prediction server]
- **Near-line:** [Pre-compute + cache]
- **Batch:** [Offline predictions]

### Latency Optimization

- Model quantization (FP32 → INT8)
- Feature caching in Redis
- Batch inference for non-real-time

## Step 5: Evaluation & Iteration

### A/B Testing

- **Control:** Current model/rule-based system
- **Treatment:** New ML model
- **Duration:** 2 weeks minimum
- **Metrics:** Primary (business), secondary (ML), guardrail

### Monitoring

- **Data drift:** Monitor feature distributions
- **Model drift:** Track prediction distributions
- **Performance:** Latency, throughput, error rates

## Step 6: Edge Cases & Scale

### Failure Modes

| Failure | Impact | Mitigation |
|---------|--------|------------|
| Model returns garbage | Bad UX | Fallback to rule-based |
| Feature store down | Predictions stale | Cache last known features |
| Spike in traffic | Latency increase | Auto-scaling + rate limiting |

### Scaling Considerations

- Horizontal scaling of model servers
- Sharding for large feature stores
- Async processing for non-critical paths

## Common Mistakes

!!! warning "What Candidates Miss"
    - Jumping to model selection before understanding the problem
    - Ignoring data quality and labeling
    - Not discussing serving latency
    - Forgetting about monitoring and iteration
    - Not considering fallback strategies

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Clarifications | Understand requirements, ask questions |
| 3-8 min | High-Level Architecture | Draw the system diagram |
| 8-15 min | Data & Features | Data sources, labeling, feature engineering |
| 15-22 min | Model | Selection, architecture, training |
| 22-27 min | Serving | Inference architecture, latency |
| 27-30 min | Evaluation & Monitoring | A/B testing, drift detection |
