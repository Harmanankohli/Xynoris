---
title: ML & LLM System Design
tags:
  - ml-system-design
  - "difficulty: beginner"
last_reviewed: 2026-07
---

# ML & LLM System Design

**Learn from real production systems to ace your system design interviews.**

<div class="grid cards" markdown>

- :material-chart-line:{ .lg .middle } **50+ Case Studies**

    ---

    Production ML systems modeled after real architectures at top companies

- :material-domain:{ .lg .middle } **12 Domains**

    ---

    Recommendations, Search, Ads, Trust & Safety, NLP, Vision, Forecasting, and more

- :material-office-building:{ .lg .middle } **30+ Companies**

    ---

    Netflix, Uber, Airbnb, Google, Meta, Spotify, DoorDash, LinkedIn, Stripe, and others

- :material-clock-outline:{ .lg .middle } **6 Mock Interviews**

    ---

    Timed walkthrough scripts in 30-minute and 45-minute formats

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
```

### New to System Design?

Start with the **[Framework](framework/index.md)** — an 8-step process for tackling any ML system design problem. Each step has its own deep-dive page covering theory, patterns, and interview tips.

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
```

---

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
