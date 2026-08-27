---
title: ML & LLM System Design
tags:
  - ml-system-design
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# ML & LLM System Design

System design interviews test whether you can turn a vague product goal into a measurable, deployable, monitorable ML system. The best answers are not architecture diagrams alone; they show tradeoff judgment under constraints.

<div class="grid cards" markdown>

- :material-chart-line:{ .lg .middle } **Case Studies**

    ---

    End-to-end designs across recommendations, search, ads, safety, NLP, vision, marketplaces, and GenAI

- :material-domain:{ .lg .middle } **Domain Patterns**

    ---

    Candidate generation, ranking, retrieval, labeling, feedback loops, experimentation, and monitoring

- :material-office-building:{ .lg .middle } **Company Context**

    ---

    Product and infrastructure patterns inspired by major ML-heavy companies

- :material-clock-outline:{ .lg .middle } **Mock Interviews**

    ---

    Timed walkthrough scripts for practicing structure, prioritization, and communication

</div>

---

## How to Use This Section

```mermaid
flowchart LR
    A["1. Learn the\nFramework"] --> B["2. Pick a\nDomain"]
    B --> C["3. Study Case\nStudies"]
    C --> D["4. Practice with\nMock Interviews"]
    D -->|"Iterate"| B

    style A fill:#4A90D9,color:#fff
    style B fill:#50B86C,color:#fff
    style C fill:#E8A838,color:#fff
    style D fill:#D9534F,color:#fff

linkStyle default stroke:#888,stroke-width:1.5px;
```

### New to System Design?

Start with the **[Framework](framework/index.md)**. It gives you an 8-step process: requirements, metrics, data, features, model, serving, evaluation, and monitoring. Use the framework until it becomes a default checklist, then adapt it to the domain.

## What Interviewers Listen For

| Dimension | Strong Signal |
|-----------|---------------|
| Requirements | You clarify users, constraints, latency, freshness, scale, and failure tolerance before choosing models |
| Metrics | You separate product metrics, model metrics, guardrail metrics, and operational metrics |
| Data strategy | You discuss labels, logging, bias, leakage, privacy, cold start, and feedback loops |
| Model choice | You start simple, justify complexity, and explain how the model is trained and refreshed |
| Serving | You handle online/offline paths, fallbacks, caching, batch vs. real-time features, and cost |
| Evaluation | You combine offline evals, shadow tests, A/B tests, human review, and counterfactual analysis |
| Monitoring | You track data drift, model drift, business regressions, system health, and incident response |

### Picking a Domain

Each domain section follows the same structure:

| Section | What You'll Learn |
|---|---|
| **Domain Index** | Overview, common architecture patterns, and which case study to start with |
| **Case Studies** | End-to-end system designs modeled after real production systems |
| **Interview Angle** | Every case study includes sample interview questions and scored responses |

### Going Deeper into GenAI Systems

GenAI is the fastest-growing system design domain. Two dedicated sub-sections cover this area:

| Section | Pages | What You'll Learn |
|---------|-------|-------------------|
| [GenAI Case Studies](genai-case-studies/index.md) | 8 | RAG search, code generation, AI agent platforms, LLM gateways, voice AI assistants |
| [GenAI Production Systems](genai-production-systems/index.md) | 9 | Conversational AI, guardrails, agent interoperability, fine-tuning platforms, evaluation pipelines |

Both sections follow the same structure as the traditional domains — domain overview, case studies, and interview angles with sample questions.

### Prepping for Interviews?

Jump straight to **[Mock Interviews](mock-interviews/index.md)** for timed walkthrough scripts. Practice with a timer, record yourself, and compare against the scripts.

---

## What's Inside

```mermaid
flowchart TB
    subgraph Framework["System Design Framework"]
        F1["Requirements & Scope"]
        F2["Metrics Design"]
        F3["Data Strategy"]
        F4["Feature Engineering"]
        F5["Model Selection"]
        F6["Serving & Inference"]
        F7["Evaluation & Experimentation"]
        F8["Monitoring & Iteration"]
    end

    subgraph Domains["Domain Deep Dives"]
        D1["Recommendation Systems"]
        D2["Search & Ranking"]
        D3["Ads & Monetization"]
        D4["Trust & Safety"]
        D5["NLP Systems"]
        D6["Computer Vision"]
        D7["Forecasting & Planning"]
        D8["Marketplace & Matching"]
        D9["Health & Science"]
    end

    subgraph GenAI["GenAI Systems"]
        G1["GenAI Case Studies"]
        G2["GenAI Production Systems"]
    end

    subgraph Infra["Infrastructure"]
        I1["Feature Platforms"]
        I2["Experiment Platforms"]
        I3["ML Platform Design"]
        I4["Training Pipelines"]
        I5["Model Management"]
        I6["Data Quality"]
    end

    subgraph Practice["Interview Practice"]
        P1["Company Architectures"]
        P2["Mock Interviews"]
    end

    Framework --> Domains
    Framework --> GenAI
    Domains --> Practice
    GenAI --> Practice
    Infra --> Domains
    Infra --> GenAI

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Quick Navigation

| Area | Pages | Best For |
|---|---|---|
| [Framework](framework/index.md) | 9 | Learning the systematic approach |
| [Recommendation Systems](recommendation-systems/index.md) | 8 | Most common interview topic |
| [Search & Ranking](search-and-ranking/index.md) | 7 | Second most common topic |
| [Ads & Monetization](ads-and-monetization/index.md) | 6 | Ad-tech interviews (Google, Meta) |
| [Trust & Safety](trust-and-safety/index.md) | 6 | Fraud/integrity roles |
| [NLP Systems](nlp-systems/index.md) | 6 | NLP-specific roles |
| [Computer Vision](computer-vision/index.md) | 6 | CV-specific roles |
| [Forecasting & Planning](forecasting-and-planning/index.md) | 6 | Logistics/marketplace companies |
| [Marketplace & Matching](marketplace-and-matching/index.md) | 5 | Uber, Airbnb, LinkedIn |
| [Health & Science](health-and-science/index.md) | 4 | Healthcare/biotech ML |
| [Generative Recommenders](recommendation-systems/generative-recommenders.md) | 1 | Generative models for next-gen recommendations |
| [Deep Research System](genai-case-studies/deep-research-system.md) | 1 | Autonomous deep research agent system design |
| [GenAI Case Studies](genai-case-studies/index.md) | 8 | LLM application design |
| [GenAI Production Systems](genai-production-systems/index.md) | 9 | LLM infrastructure/platform |
| [Infrastructure](infrastructure/index.md) | 13 | Cross-cutting production concerns |
| [Company Architectures](company-architectures/index.md) | 9 | "How X does ML" deep dives |
| [Mock Interviews](mock-interviews/index.md) | 7 | Timed practice walkthroughs |

## Practice Standard

For every case study, practice producing the answer in this order:

1. Clarify the product goal and users.
2. Define primary, secondary, guardrail, and operational metrics.
3. Describe data sources, labels, logging, privacy, and training examples.
4. Propose a baseline and one higher-complexity model.
5. Design batch, streaming, and online serving paths where relevant.
6. Explain evaluation, experimentation, launch, monitoring, and iteration.
7. Name at least three failure modes and how you would detect them.

If your answer jumps straight to "use embeddings" or "train a transformer," slow down. System design rounds reward the reasoning that leads to the model, not the model name by itself.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What are the two most common ML system design interview topics according to this guide?", "options": ["NLP Systems and Computer Vision", "Recommendation Systems and Search & Ranking", "Ads & Monetization and Trust & Safety", "GenAI Case Studies and Infrastructure"], "correct": 1, "explanation": "Recommendation Systems is the most common interview topic, and Search & Ranking is the second most common topic. These domains appear frequently because they are foundational to many products (Netflix recommendations, Google search, Amazon product ranking, etc.) and test core ML system design skills like ranking models, candidate generation, and serving at scale."}, {"question": "What is the recommended 4-step process for using this system design section?", "options": ["Read all case studies, memorize frameworks, practice coding, apply to jobs", "Learn the Framework → Pick a Domain → Study Case Studies → Practice with Mock Interviews", "Study company architectures → Build projects → Interview prep → Mock interviews", "Start with GenAI → Master infrastructure → Practice domains → Interview"], "correct": 1, "explanation": "The recommended process is: (1) Learn the Framework (8-step systematic approach), (2) Pick a Domain (choose based on target company/role), (3) Study Case Studies (real production systems), (4) Practice with Mock Interviews (timed walkthroughs). This progression moves from general principles to domain-specific patterns to hands-on practice, ensuring both understanding and interview readiness."}, {"question": "What is the 8-step ML system design framework?", "options": ["Data collection → Model training → Evaluation → Deployment → Monitoring → Debugging → Scaling → Maintenance", "Requirements & Scope → Metrics Design → Data Strategy → Feature Engineering → Model Selection → Serving & Inference → Evaluation & Experimentation → Monitoring & Iteration", "Problem definition → Literature review → Baseline model → Hyperparameter tuning → Model comparison → Production deployment → A/B testing → Rollout", "Stakeholder alignment → Data pipeline → Model development → Offline evaluation → Online testing → Launch → Maintenance → Iteration"], "correct": 1, "explanation": "The 8-step framework is: (1) Requirements & Scope, (2) Metrics Design, (3) Data Strategy, (4) Feature Engineering, (5) Model Selection, (6) Serving & Inference, (7) Evaluation & Experimentation, (8) Monitoring & Iteration. This systematic approach covers the full ML lifecycle and ensures you address all critical aspects of system design in interviews."}, {"question": "Why are there two separate GenAI sub-sections (GenAI Case Studies and GenAI Production Systems)?", "options": ["To separate easy and hard topics", "GenAI Case Studies covers LLM application design (RAG, agents, gateways), while GenAI Production Systems covers LLM infrastructure/platform (guardrails, evaluation, fine-tuning platforms)", "One is for beginners and one is for experts", "To cover different programming languages"], "correct": 1, "explanation": "GenAI Case Studies (8 pages) focuses on LLM application design — RAG search, code generation, AI agent platforms, LLM gateways, voice AI assistants. GenAI Production Systems (9 pages) focuses on LLM infrastructure/platform concerns — conversational AI, guardrails, agent interoperability, fine-tuning platforms, evaluation pipelines. This separation reflects the two main types of GenAI system design questions: building GenAI applications vs. building the platforms that support them."}]'></div>
