---
title: "Pre-training & Large-Scale Training"
tags:
  - genai
  - pretraining
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Pre-training & Large-Scale Training

## TL;DR

Pre-training is where LLMs learn language from scratch — and understanding how it works is expected even for applied roles, where "design a domain-specific pre-training pipeline" is a common system design question. This section covers data curation, pre-training objectives (CLM, MLM, FIM), training dynamics (scaling laws, loss curves, stability), and large-scale infrastructure (3D parallelism, FSDP, mixed precision).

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

linkStyle default stroke:#888,stroke-width:1.5px;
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

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why is understanding pre-training important even for applied ML roles?", "options": ["It&#39;s only relevant for research positions", "\"Design a domain-specific pre-training pipeline\" is a common system design interview question", "Pre-training is outdated with the availability of foundation models", "Pre-training only matters for NLP, not multimodal models"], "correct": 1, "explanation": "Even in applied roles, understanding pre-training is essential. System design questions like \"design a domain-specific pre-training pipeline for legal or medical documents\" test knowledge of data curation, training objectives, scaling laws, and infrastructure. With continued pre-training and domain adaptation becoming standard practice, pre-training knowledge is no longer niche research expertise."}, {"question": "What is the most critical factor determining pre-trained model quality?", "options": ["Model architecture", "Data quality and curation", "Training duration", "GPU hardware"], "correct": 1, "explanation": "Data quality determines model quality. The famous \"garbage in, garbage out\" principle applies doubly to LLMs: models trained on low-quality web scrapes inherit biases, factual errors, and toxic content. Modern pre-training pipelines spend enormous effort on deduplication, quality filtering, and careful data mixing. The Chinchilla paper showed that data quality matters as much as quantity in scaling laws."}, {"question": "What does CLM (Causal Language Modeling) mean as a pre-training objective?", "options": ["The model learns to classify text into categories", "The model predicts the next token given all previous tokens (left-to-right autoregressive prediction)", "The model fills in masked tokens in the middle of a sequence", "The model translates between languages"], "correct": 1, "explanation": "CLM (Causal Language Modeling) is the standard autoregressive objective: predict the next token given all previous tokens. GPT-style models are trained this way. The model sees \"The cat sat on the\" and learns to predict \"mat\". This causal (left-to-right) masking ensures the model can only attend to past tokens, making it naturally suited for text generation."}]'></div>


