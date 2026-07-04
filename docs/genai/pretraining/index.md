---
title: "Pre-training & Large-Scale Training"
tags:
  - genai
  - pretraining
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Pre-training & Large-Scale Training

## Why Pre-training Knowledge Matters

Research-heavy roles at DeepMind, Meta FAIR, Google Research, Anthropic, and OpenAI expect understanding of how LLMs are trained from scratch. Even applied roles now ask "How would you pre-train a domain-specific LLM?" as a system design question. Understanding pre-training helps you reason about model capabilities, failure modes, and the trade-offs that shaped the models you use daily.

## The Pre-training Pipeline

```mermaid
graph LR
    A[Data Curation] --> B[Tokenization]
    B --> C[Training Infrastructure Setup]
    C --> D[Pre-training]
    D --> E[Evaluation]
    E --> F[Continued Pre-training / Fine-tuning]

    style A fill:#e3f2fd
    style D fill:#fff3e0
```

## Pages in This Section

- [Pre-training Objectives](pretraining-objectives.md) — CLM, MLM, Prefix LM, UL2, Fill-in-the-Middle
- [Data Curation](data-curation.md) — Web crawling, deduplication, quality filtering, data mixing
- [Training Infrastructure](training-infrastructure.md) — FSDP, DeepSpeed, Megatron-LM, GPU clusters
- [Training Dynamics](training-dynamics.md) — Loss curves, scaling laws, learning rate schedules

## Recommended Reading Order

| Order | Page | Why |
|-------|------|-----|
| 1 | [Pre-training Objectives](pretraining-objectives.md) | What we're optimizing and why |
| 2 | [Data Curation](data-curation.md) | Data quality determines model quality |
| 3 | [Training Infrastructure](training-infrastructure.md) | How to actually run training at scale |
| 4 | [Training Dynamics](training-dynamics.md) | What happens during training, scaling laws |


