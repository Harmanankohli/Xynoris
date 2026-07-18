---
title: "Synthetic Data & Data Flywheels"
tags:
  - genai
  - synthetic-data
  - "difficulty: intermediate"
last_reviewed: 2026-07
---

# Synthetic Data & Data Flywheels

## TL;DR

Synthetic data is how you bootstrap models in low-resource domains, scale annotation 100-1000x cheaper than humans, and build the data flywheels that power continuous improvement. This section covers data labeling with LLMs, synthetic data generation (Self-Instruct, Evol-Instruct), and self-improvement loops (Constitutional AI, RLAIF, self-play, STaR) — a core competency at Anthropic, OpenAI, and frontier labs.

## The Synthetic Data Pipeline

```mermaid
graph LR
    A[Seed Data / Instructions] --> B[LLM Generation]
    B --> C[Quality Filtering]
    C --> D[Training / Fine-tuning]
    D --> E[Improved Model]
    E -->|Data Flywheel| B

    style A fill:#e3f2fd
    style E fill:#e8f5e9

linkStyle default stroke:#888,stroke-width:1.5px;
```

## Pages in This Section

- [Synthetic Data Generation](synthetic-data-generation.md) — Techniques, quality control, diversity
- [LLM Data Labeling](llm-data-labeling.md) — LLM-as-annotator, active learning, hybrid pipelines
- [Self-Improvement & Data Flywheels](self-improvement.md) — Constitutional AI, RLAIF, model collapse

## Recommended Reading Order

| Order | Page | Why |
|-------|------|-----|
| 1 | [Synthetic Data Generation](synthetic-data-generation.md) | Core techniques for generating training data |
| 2 | [LLM Data Labeling](llm-data-labeling.md) | Practical: scaling annotation with LLMs |
| 3 | [Self-Improvement & Data Flywheels](self-improvement.md) | Advanced: closed-loop improvement systems |

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the primary cost advantage of using LLMs for data labeling?", "options": ["LLMs are 2-3x cheaper than human annotators", "LLMs can scale annotation 100-1000x cheaper than humans while maintaining comparable quality", "LLMs only reduce costs for classification tasks", "LLMs eliminate the need for quality control"], "correct": 1, "explanation": "LLMs can scale annotation 100-1000× cheaper than human annotators. A human annotator might cost $0.10-1.00 per label; an LLM call costs $0.0001-0.01 per label. This dramatic cost reduction enables annotation at previously impossible scales. However, quality filtering and spot-checking with human annotators is still necessary to ensure the synthetic labels are reliable."}, {"question": "What is a data flywheel in the context of synthetic data?", "options": ["A one-time data generation process", "A closed-loop system where an improved model generates better training data, which further improves the model", "A data storage optimization technique", "A method for compressing training datasets"], "correct": 1, "explanation": "A data flywheel is a closed-loop improvement system: (1) Model generates synthetic data, (2) Filter for quality, (3) Train on the synthetic data, (4) The improved model generates even better data. This creates a virtuous cycle. Constitutional AI and RLAIF are examples: the model critiques its own outputs, generating preference data that makes it more helpful and harmless, which makes its critiques better."}, {"question": "Why is synthetic data particularly valuable in low-resource domains?", "options": ["It&#39;s faster to generate", "You can bootstrap models when human-labeled data is scarce or expensive (e.g., medical, legal, specialized technical domains)", "It produces more accurate labels than humans", "It requires no validation"], "correct": 1, "explanation": "Synthetic data is how you bootstrap models in low-resource domains where human expertise is rare and expensive. In medical diagnostics, legal case analysis, or niche technical domains, expert annotators are costly and slow. LLMs can generate initial training data from seed examples, rules, or few-shot prompts, enabling model development when collecting thousands of human labels would be prohibitively expensive or time-consuming."}]'></div>
