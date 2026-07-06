---
title: "Design a [System Name]"
tags:
  - system-design
  - "difficulty: hard"
  - "companies: google, meta, amazon"
---

# Design a [System Name]

> **TL;DR:** Start with constraints, not models. The model that fits your latency budget, data regime, and team capacity beats the most powerful one every time. Frame every choice as a trade-off: speed vs. accuracy, cost vs. complexity, freshness vs. staleness. Get the data right first — no model fixes bad labels.

## Problem Statement

!!! quote "Interviewer Prompt"
    "Design an ML-powered [system] for [whom]. It [does what], handles [scale], and optimizes for [metric]."

## Clarifying Questions to Ask

Before diving in, clarify these with the interviewer:

1. **Scale vs. cost:** What QPS? How many users or items?
2. **Latency vs. freshness:** What response time? (real-time: <100ms, near-real-time: <1s, batch: minutes). How stale can the data be?
3. **Data:** What's available? How fresh does it need to be?
4. **Metrics:** What are we optimizing for? Accuracy, revenue, engagement — pick one. Optimizing for everything optimizes for nothing.
5. **Capacity vs. accuracy:** Any model size constraints? Infrastructure or regulatory limits? A more powerful model often costs more at serving time.

## High-Level Architecture

Think of this architecture like a restaurant kitchen. Raw ingredients (data sources) arrive from suppliers. The feature store is the pantry — ingredients prepped and ready to use. The training pipeline develops the recipes; the model server is the line cook executing orders during service. The API gateway is the waiter taking requests and delivering plates. Monitoring is the health inspector who never leaves.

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

Frame this as an ML problem before you pick a model. What are you predicting, and how do you measure success?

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

Labels make or break your system. Define them explicitly:

- **Positive signal:** [What constitutes a positive example]
- **Negative signal:** [What constitutes a negative example]
- **Implicit vs. explicit:** [Which signals you use and why]

### Feature Engineering

| Feature | Type | Description |
|---------|------|-------------|
| user_age | Numerical | User's age |
| item_category | Categorical | Item category |
| user_item_history | Sequence | Interaction history |

## Step 3: Model

### Model Selection

The goal isn't the most powerful model — it's the model that fits your constraints. Every choice is a trade-off.

| Model | Speed vs. Accuracy | Capacity vs. Interpretability | Verdict |
|-------|--------------------|-------------------------------|---------|
| Logistic Regression | Fast, limited accuracy | Low capacity, fully interpretable | Baseline |
| Deep Neural Network | Slower, high accuracy | High capacity, opaque | Production |
| [Specific Model] | [Speed vs. accuracy] | [Capacity vs. interpretability] | [Decision] |

### Architecture

```mermaid
graph LR
    A[Input Features] --> B[Embedding Layer]
    B --> C[Dense Layers]
    C --> D[Output Layer]
```

Think of this pipeline like an assembly line. Features enter at one end as raw materials. The embedding layer converts each feature into a dense vector — like sorting raw parts into labeled bins. Dense layers learn patterns by passing information forward through successive transformations, like workers on the line adding value at each station. The output layer produces the final prediction — the finished product.

### Training Strategy

- **Data split:** Train 80%, Val 10%, Test 10%
- **Training frequency:** [Daily / hourly / continuous — pick according to data velocity]
- **Loss function:** [Choice and why — tie it to your business metric]
- **Optimization:** [Adam, SGD, or something else — and why it fits]

## Step 4: Serving & Inference

### Architecture Choice

**Latency vs. cost vs. freshness.** Pick your trade-off:

- **Online serving:** [Real-time prediction server — lowest latency, highest cost]
- **Near-line:** [Pre-compute + cache — good for predictable traffic]
- **Batch:** [Offline predictions — cheapest, but stalest]

### Latency Optimization

Three reliable levers for cutting latency:

- Model quantization (FP32 → INT8)
- Feature caching in Redis
- Batch inference for non-real-time paths

## Step 5: Evaluation & Iteration

### A/B Testing

- **Control:** Current model or rule-based system
- **Treatment:** New ML model
- **Duration:** 2 weeks minimum (catch weekly cycles)
- **Metrics:** Primary (business), secondary (ML), guardrail

### Monitoring

Pick monitors based on failure impact. Not every system needs all three:

- **Data drift:** Monitor feature distributions — catches upstream changes
- **Model drift:** Track prediction distributions — catches concept shift
- **Performance:** Latency, throughput, error rates — the canary in the coal mine

## Step 6: Edge Cases & Scale

### Failure Modes

| Failure | Impact | Mitigation |
|---------|--------|------------|
| Model returns garbage | Bad UX | Fallback to rule-based |
| Feature store down | Predictions stale | Cache last known features |
| Spike in traffic | Latency increase | Auto-scaling + rate limiting |

### Scaling Considerations

Plan for growth before you need it:

- Horizontal scaling of model servers
- Sharding for large feature stores
- Async processing for non-critical paths

## Common Mistakes

!!! warning "What Candidates Miss"
    - Jumping to model selection before you understand the problem
    - Ignoring data quality and labeling
    - Skipping the serving latency discussion
    - Forgetting monitoring and iteration
    - Leaving out fallback strategies

## 30-Minute Walkthrough Outline

| Time | Section | Key Points |
|------|---------|------------|
| 0-3 min | Problem & Clarifications | Understand requirements, ask clarifying questions |
| 3-8 min | High-Level Architecture | Draw the system diagram, explain each component |
| 8-15 min | Data & Features | Data sources, labeling, feature engineering |
| 15-22 min | Model | Selection, architecture, training |
| 22-27 min | Serving | Inference architecture, latency optimization |
| 27-30 min | Evaluation & Monitoring | A/B testing, drift detection |
