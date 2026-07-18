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

```mermaid
flowchart LR
    ROOT["ML System Design Framework"]

    SG0["Requirements and Scope"]

    SG1["Metrics Design"]

    SG2["Data Strategy"]

    SG3["Feature Engineering"]

    SG4["Model Selection and Training"]

    SG5["Serving and Inference"]

    SG6["Evaluation and Experimentation"]

    SG7["Monitoring and Iteration"]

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the key principle for time allocation in ML system design interviews?", "options": ["Spend equal time on all 8 steps", "Spend more time on the phases your interviewer engages with - if they probe on data, go deeper there and trim later sections", "Always spend the most time on model selection", "Follow the exact time allocation guide strictly"], "correct": 1, "explanation": "The key principle is: Spend more time on the phases your interviewer engages with. If they probe on data, go deeper there and trim later sections. This adaptive approach shows judgment and communication skills — you follow the interviewers interest signals rather than robotically covering all steps equally. The time guides are starting points, not rigid scripts."}, {"question": "For a GenAI/LLM system design problem, which areas should you go deep on?", "options": ["Feature engineering and model training", "Data (prompt engineering), Serving (cost/latency), Evaluation", "Requirements and metrics only", "All steps equally"], "correct": 1, "explanation": "For GenAI/LLM problems, go deep on: Data (prompt engineering, retrieval, RAG), Serving (cost per token, latency, streaming, KV-cache), and Evaluation (LLM-as-judge, faithfulness, toxicity). You can skim feature engineering since traditional feature engineering matters less when using foundation models. This prioritization reflects what actually matters in production LLM systems."}, {"question": "How do metrics differ between Traditional ML and GenAI/LLM system design?", "options": ["They are exactly the same", "Traditional ML uses AUC, NDCG, CTR while GenAI/LLM uses faithfulness, toxicity, user satisfaction, cost", "GenAI does not need metrics", "Traditional ML has more metrics"], "correct": 1, "explanation": "Traditional ML focuses on quantitative offline metrics like AUC, NDCG (ranking quality), and CTR (click-through rate). GenAI/LLM systems add new metric categories: faithfulness (groundedness in provided context), toxicity (safety), user satisfaction (often measured via ratings or LLM-as-judge), and cost (token usage directly drives infrastructure spend). Both have A/B metrics, but GenAI requires measuring dimensions that did not exist in traditional ML."}, {"question": "What does the framework provide, and what do the case studies add?", "options": ["The framework provides examples and case studies provide theory", "The framework gives you the skeleton (8-step structure); the case studies add the muscle (domain-specific engineering depth)", "The framework is for beginners and case studies are for experts", "They are independent and do not relate"], "correct": 1, "explanation": "The framework gives you the skeleton — the 8-step structure that applies to every ML system design problem. The case studies add the muscle — they show where each domain invests engineering depth. For example, recommendation systems go deep on multi-stage modeling and serving, while fraud detection goes deep on imbalanced data and monitoring. The framework ensures coverage; the case studies teach domain expertise."}]'></div>
