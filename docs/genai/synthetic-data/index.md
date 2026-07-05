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
