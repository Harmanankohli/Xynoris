---
title: ML Infrastructure
tags:
  - ml-system-design
  - infrastructure
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# ML Infrastructure

Cross-cutting production concerns that apply to every ML system — from feature platforms to GPU management.

---

## Overview

ML infrastructure is the foundation that enables models to move from notebooks to production at scale. Unlike model architectures (which change per use case), infrastructure patterns are broadly reusable.

The key insight: **most production ML failures are infrastructure failures, not model failures.** A mediocre model with great infrastructure outperforms a great model with poor infrastructure.

```mermaid
flowchart LR
    ROOT["ML Infrastructure"]

    subgraph SG0["Data and Features"]
        N0_0["Feature Platforms"]
        N0_1["Data Quality"]
        N0_2["Online-Offline Consistency"]
        N0_3["Embedding Infrastructure"]
    end

    subgraph SG1["Training and Models"]
        N1_0["Training Pipelines"]
        N1_1["GPU Infrastructure"]
        N1_2["Model Management"]
    end

    subgraph SG2["Serving and Production"]
        N2_0["Real-Time ML"]
        N2_1["Edge and On-Device"]
    end

    subgraph SG3["Governance and Platform"]
        N3_0["Experiment Platforms"]
        N3_1["Privacy and Compliance"]
        N3_2["ML Platform Design"]
    end

    ROOT --> SG0
    ROOT --> SG1
    ROOT --> SG2
    ROOT --> SG3

linkStyle default stroke:#888,stroke-width:1.5px;
```

```mermaid
graph TB
    subgraph "Data Infrastructure"
        FS[Feature Platforms]
        DQ[Data Quality]
        OC[Online-Offline Consistency]
    end

    subgraph "Training Infrastructure"
        TP[Training Pipelines]
        GPU[GPU Infrastructure]
        MM[Model Management]
    end

    subgraph "Serving Infrastructure"
        RT[Real-Time ML]
        EI[Embedding Infrastructure]
        EDGE[Edge ML]
    end

    subgraph "Governance Infrastructure"
        EP[Experiment Platforms]
        PC["Privacy & Compliance"]
        MLP[ML Platform Design]
    end

    FS --> TP
    TP --> MM
    MM --> RT
    RT --> EP
    DQ --> OC
    OC --> TP
    GPU --> TP
    EI --> RT
    EDGE --> RT
    PC --> MLP

linkStyle default stroke:#888,stroke-width:1.5px;
```

---

## Architecture Patterns

### Pattern 1: Feature Store + Online Serving

The most common production ML architecture:

```text
Data → Feature Store → Training Pipeline → Model Registry → Online Serving
              ↓
       Online Store → Real-Time Feature Serving
```

**When to use**: Any system with real-time predictions (recommendations, fraud, pricing).

### Pattern 2: Batch Pipeline + Batch Serving

Simpler architecture for non-real-time use cases:

```text
Data → Spark Pipeline → Training → Model → Batch Inference → Output Table
```

**When to use**: Churn prediction, propensity scoring, reporting — where latency is measured in hours.

### Pattern 3: Stream Processing + Online Learning

For rapidly changing distributions:

```text
Events → Kafka → Flink (feature computation) → Online Model → Predictions
                        ↓
                 Model Update (online learning)
```

**When to use**: Dynamic pricing, trending detection, real-time personalization.

### Pattern 4: RAG Pipeline

For knowledge-intensive GenAI applications:

```text
Documents → Embedding → Vector Store → Retrieval → LLM → Response
```

**When to use**: Enterprise search, customer support, document Q&A.

---

## Topics

### Data & Features

| Topic | Key Question | Start Here If... |
|-------|-------------|-------------------|
| [Feature Platforms](feature-platforms.md) | How do we compute and serve features consistently? | You have training-serving skew |
| [Data Quality Systems](data-quality-systems.md) | How do we catch bad data before it breaks models? | Models degrade silently |
| [Online-Offline Consistency](online-offline-consistency.md) | How do we ensure training and serving match? | Production accuracy < offline accuracy |
| [Embedding Infrastructure](embedding-infrastructure.md) | How do we compute, store, and serve embeddings? | Building search, recommendations, or RAG |

### Training & Models

| Topic | Key Question | Start Here If... |
|-------|-------------|-------------------|
| [Training Pipelines](training-pipelines.md) | How do we orchestrate and reproduce training? | Training is manual and fragile |
| [GPU Infrastructure](gpu-infrastructure.md) | How do we manage and optimize GPU resources? | GPU costs are high, utilization is low |
| [Model Management](model-management.md) | How do we version, govern, and rollback models? | No central model catalog |

### Serving & Production

| Topic | Key Question | Start Here If... |
|-------|-------------|-------------------|
| [Real-Time ML Systems](real-time-ml-systems.md) | How do we serve predictions with sub-second features? | Batch features are too stale |
| [Edge and On-Device ML](edge-and-on-device-ml.md) | How do we run models on mobile/IoT? | Need on-device inference |

### Governance & Platform

| Topic | Key Question | Start Here If... |
|-------|-------------|-------------------|
| [Experiment Platforms](experiment-platforms.md) | How do we measure the impact of changes? | No rigorous A/B testing |
| [Privacy and Compliance](privacy-and-compliance.md) | How do we handle GDPR, bias, and PII? | Operating in regulated industry |
| [ML Platform Design](ml-platform-design.md) | How do we build infrastructure for ML teams? | Every team reinvents infrastructure |

---

## Recommended Reading Order

### For ML Platform Engineers

1. [ML Platform Design](ml-platform-design.md) — Understand the big picture
2. [Feature Platforms](feature-platforms.md) — The most impactful single component
3. [Training Pipelines](training-pipelines.md) — Orchestrate the training lifecycle
4. [Model Management](model-management.md) — Govern models in production
5. [GPU Infrastructure](gpu-infrastructure.md) — Optimize the most expensive resource

### For ML Engineers

1. [Online-Offline Consistency](online-offline-consistency.md) — The #1 production bug
2. [Real-Time ML Systems](real-time-ml-systems.md) — When batch is not enough
3. [Embedding Infrastructure](embedding-infrastructure.md) — Powering modern ML
4. [Data Quality Systems](data-quality-systems.md) — Preventing silent failures

### For Interview Preparation

1. [ML Platform Design](ml-platform-design.md) — Breadth question favorite
2. [Feature Platforms](feature-platforms.md) — Comes up in every ML system design
3. [Experiment Platforms](experiment-platforms.md) — Measuring impact
4. [Privacy and Compliance](privacy-and-compliance.md) — Regulated industry interviews

---

## Common Architecture Decisions

| Decision | Option A | Option B | When to Choose A |
|----------|----------|----------|-----------------|
| **Feature store** | Build | Buy (Tecton/SageMaker) | < 5 models, simple features |
| **Orchestration** | Airflow | Kubeflow | Already on Kubernetes |
| **Serving** | REST API | gRPC | Latency-sensitive (< 50ms) |
| **GPU management** | SLURM | Kubernetes | HPC workloads |
| **Vector store** | pgvector | Milvus/Qdrant | < 1M vectors, existing PostgreSQL |
| **Monitoring** | Custom | Managed (Monte Carlo) | Data quality is critical |

---

## Key Metrics for ML Infrastructure

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **Time to production** | Idea → deployed model | < 2 weeks for standard models |
| **Feature freshness** | Data age at serving time | Per use case SLA |
| **Model serving latency** | p99 prediction time | < 50ms for real-time |
| **GPU utilization** | Compute efficiency | > 80% during training |
| **Experiment velocity** | Experiments per team per month | > 5 |
| **Infrastructure cost per prediction** | Total cost / predictions | Decreasing over time |
| **Incident MTTR** | Time to resolve ML incidents | < 1 hour |

---

## Cross-Cutting Concerns

Every infrastructure topic intersects with these concerns:

- **Cost** — GPU compute, storage, and serving costs dominate ML budgets. Optimize aggressively.
- **Reliability** — ML systems fail silently (model degradation) unlike traditional systems (errors). Monitor predictions, not just uptime.
- **Security** — Model poisoning, data exfiltration, adversarial inputs. ML expands the attack surface.
- **Observability** — You cannot fix what you cannot see. Invest in feature monitoring, prediction logging, and drift detection.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is ML infrastructure considered a cross-cutting concern in system design?", "options": ["It is unrelated to ML applications", "ML infrastructure (feature platforms, experiment platforms, training pipelines, model management) serves all ML applications, enabling teams to build models faster without reinventing serving, monitoring, and experimentation", "Infrastructure is only for large companies", "Infrastructure does not affect model performance"], "correct": 1, "explanation": "ML infrastructure is cross-cutting because components like feature stores, experiment platforms, training pipelines, and model registries serve all ML applications across the company. Instead of every team building their own feature computation, A/B testing framework, or model deployment pipeline, centralized infrastructure enables teams to launch models 10x faster. Good infrastructure is the difference between teams spending 80% of time on plumbing vs. 80% on modeling."}]'></div>
