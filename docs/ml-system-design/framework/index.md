---
title: System Design Framework Overview
tags:
  - ml-system-design
  - framework
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# System Design Framework Overview

An 8-step framework for tackling ML and LLM system design interviews. This is your mental checklist — use it to stay organized, cover every critical area, and demonstrate depth without getting lost in the weeds.

---

## The 8-Step Process

```mermaid
flowchart TD
    A["1. Requirements\n& Scope"] --> B["2. Metrics\nDesign"]
    B --> C["3. Data\nStrategy"]
    C --> D["4. Feature\nEngineering"]
    D --> E["5. Model Selection\n& Training"]
    E --> F["6. Serving\n& Inference"]
    F --> G["7. Evaluation\n& Experimentation"]
    G --> H["8. Monitoring\n& Iteration"]
    H -->|"Iterate"| D

    style A fill:#4A90D9,color:#fff
    style B fill:#4A90D9,color:#fff
    style C fill:#50B86C,color:#fff
    style D fill:#50B86C,color:#fff
    style E fill:#E8A838,color:#fff
    style F fill:#E8A838,color:#fff
    style G fill:#D9534F,color:#fff
    style H fill:#D9534F,color:#fff
```

| Step | Page | Focus |
|---|---|---|
| 1 | [Requirements & Scope](requirements-and-scope.md) | Clarify the problem, estimate scale, discover constraints |
| 2 | [Metrics Design](metrics-design.md) | Business, online, and offline metrics — and how they connect |
| 3 | [Data Strategy](data-strategy.md) | Sources, labeling, biases, freshness, privacy |
| 4 | [Feature Engineering at Scale](feature-engineering-at-scale.md) | Feature taxonomy, computation, stores, and skew prevention |
| 5 | [Model Selection & Training](model-selection-and-training.md) | Architecture choice, training strategy, baselines |
| 6 | [Serving & Inference](serving-and-inference.md) | Patterns, latency optimization, scaling, fallbacks |
| 7 | [Evaluation & Experimentation](evaluation-and-experimentation.md) | Offline eval, A/B testing, ramp-up strategies |
| 8 | [Monitoring & Iteration](monitoring-and-iteration.md) | Drift detection, retraining, the ML flywheel |

---

## Time Allocation

### 30-Minute Interview

| Phase | Minutes | Goal |
|---|---|---|
| 1. Requirements | 2–3 | Scope the problem |
| 2. Metrics | 2–3 | Align on success criteria |
| 3. Data + Features | 5–7 | Key data sources and features |
| 4. Model | 5–7 | Architecture and training |
| 5. Serving | 4–5 | Inference and latency |
| 6. Evaluation + Monitoring | 4–5 | A/B testing and drift |

### 45-Minute Interview

| Phase | Minutes | Goal |
|---|---|---|
| 1. Requirements | 3–5 | Deep scoping |
| 2. Metrics | 3–5 | Multi-layer metrics |
| 3. Data | 5–7 | Sources, labeling, pipelines |
| 4. Features | 5–7 | Feature design and freshness |
| 5. Model | 5–7 | Architecture justification |
| 6. Serving | 5–7 | Production serving design |
| 7. Evaluation | 3–5 | A/B testing and experiments |
| 8. Monitoring | 3–5 | Drift, alerts, iteration |

**Key principle:** Spend more time on the phases your interviewer engages with. If they probe on data, go deeper there and trim later sections.

---

## When to Go Deep vs. Broad

Not every step deserves equal time. Use this decision guide:

| If the problem is about... | Go deep on... | Skim... |
|---|---|---|
| Recommendations / Search | Features, Model (multi-stage), Serving | Data labeling |
| Fraud / Trust & Safety | Data (imbalanced), Model (cost-sensitive), Monitoring | Feature engineering |
| Ads / Monetization | Metrics (multi-objective), Serving (latency), Evaluation | Data strategy |
| NLP / Text | Data (labeling), Model (architecture), Evaluation | Serving |
| GenAI / LLM | Data (prompt engineering), Serving (cost/latency), Evaluation | Feature engineering |
| Forecasting | Data (time series), Model (temporal), Monitoring (drift) | Serving |

---

## Traditional ML vs. GenAI System Design

The framework applies to both, but several steps shift meaningfully for LLM-based systems:

| Step | Traditional ML | GenAI / LLM |
|---|---|---|
| **Requirements** | Scale, latency, accuracy | Cost per query, hallucination tolerance, context window |
| **Metrics** | AUC, NDCG, CTR | Faithfulness, toxicity, user satisfaction, cost |
| **Data** | Labeled training data | Prompt-response pairs, RLHF data, knowledge bases |
| **Features** | Engineered features | Prompt construction, retrieval context, RAG |
| **Model** | Train/fine-tune a model | Prompt vs. fine-tune vs. pre-train, model routing |
| **Serving** | Model inference | Streaming, KV-cache, token budgeting, multi-model |
| **Evaluation** | Offline metrics + A/B | LLM-as-judge, human eval, regression testing |
| **Monitoring** | Drift detection | Hallucination monitoring, cost tracking, prompt injection |

---

## How Case Studies Reference This Framework

Every case study in this section follows the same 8-step structure. When you read a case study, notice which steps get the most depth — that's where the domain-specific engineering lives. The framework gives you the skeleton; the case studies add the muscle.
