---
title: "Post-Training"
tags:
  - genai
  - post-training
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Post-Training

## TL;DR

Post-training is the multi-stage pipeline that transforms a raw pre-trained language model into a useful, safe, and aligned assistant. The modern pipeline has evolved far beyond simple instruction tuning — it now includes **mid-training / annealing** (data quality ramp), **Supervised Fine-Tuning (SFT)** (format and behavior), **preference optimization** (alignment to human values), **RLVR** (reasoning via verifiable rewards), and **safety training** (guardrails and refusal). Each stage addresses a specific deficiency of the pre-trained model. The order matters: you can't align a model that doesn't follow instructions, and you can't teach reasoning to a model that isn't aligned.

## Intuition

Think of post-training like training a new employee:

1. **Pre-training** = University education. The person has broad knowledge but no job-specific skills. They can write but don't know your company's style. They can reason but don't know your domain.

2. **Mid-training / Annealing** = Internship. Higher-quality data, more focused. The person starts to specialize.

3. **SFT** = Onboarding. "Here's how we do things here." The person learns the format: how to write emails, how to present, how to respond to requests. They learn to follow instructions.

4. **Preference Optimization** = Mentorship. A mentor reviews their work and says "this is good, this isn't." The person learns what "good" means in context — helpful, honest, harmless.

5. **RLVR** = Performance training. The person practices specific skills (math, code, logic) with objective feedback. They learn to reason through hard problems.

6. **Safety Training** = Compliance training. The person learns what they can't do — legal, ethical, safety boundaries. They learn to refuse inappropriate requests.

Each stage builds on the previous one. You can't do compliance training before onboarding (the person doesn't know enough to understand the rules). You can't do performance training before mentorship (the person might optimize for the wrong thing).

!!! tip "Key Insight"
    Post-training is where most of the "personality" and "capability" of a modern LLM comes from. Two models with the same pre-training can behave very differently after post-training. GPT-4 and Claude have similar base capabilities but very different personalities, safety profiles, and reasoning abilities — all from post-training choices.

## The Modern Post-Training Pipeline

```mermaid
graph TD
    A[Pre-trained Base Model] --> B[Mid-Training / Annealing]
    B --> C[Supervised Fine-Tuning]
    C --> D[Preference Optimization]
    D --> E["RLVR: Reasoning Training"]
    E --> F[Safety Training]
    F --> G[Final Model]
    
    H[High-quality data mix] --> B
    I[Instruction data] --> C
    J[Preference pairs] --> D
    K[Verifiable rewards] --> E
    L[Safety data + red-teaming] --> F
    
    G --> M[Eval Suite]
    M -->|Regression| C
    M -->|Safety issues| F

linkStyle default stroke:#888,stroke-width:1.5px;
```

### What Each Stage Contributes

| Stage | Input | Objective | What It Teaches |
|-------|-------|-----------|-----------------|
| Mid-training / Annealing | Pre-trained model + high-quality data | Continued pre-training on curated data | Knowledge quality, domain expertise |
| SFT | Instruction-response pairs | Supervised learning on demonstrations | Format, instruction following, style |
| Preference Optimization | Preference pairs (chosen vs rejected) | Maximize reward while staying close to reference | Helpfulness, harmlessness, honesty |
| RLVR | Problems + verifiable rewards | RL on objective correctness | Reasoning, math, code |
| Safety Training | Safety data + adversarial examples | Refuse harmful requests, maintain utility | Safety boundaries, refusal behavior |

### The Order Matters

The pipeline order reflects dependencies:

1. **SFT before preference optimization**: The model must follow instructions before it can be aligned. You can't meaningfully compare "chosen" vs "rejected" responses if the model can't produce coherent responses at all.

2. **Preference optimization before RLVR**: The model should be helpful and harmless before teaching it to reason. A model that reasons brilliantly but doesn't follow instructions or is unsafe is useless.

3. **Safety training last**: Safety guardrails should be the final layer. If you train safety early, subsequent training stages might erode it. Safety training at the end ensures it "sticks."

## Who Asks This

- **ML Engineers**: "How do I post-train my base model?" — needs the full pipeline design.
- **Research Scientists**: "What's the optimal data mix for each stage?" — needs data curation and curriculum details.
- **Product Managers**: "Why does the model refuse this request?" — needs to understand safety training trade-offs.
- **Interview Candidates**: Expect questions on pipeline design, SFT vs preference optimization, catastrophic forgetting, and evaluation strategies.

## Section Map

This section covers the theory and practice of post-training:

1. **[Post-Training Pipeline](post-training-pipeline.md)** — Stage-by-stage deep dive: data, objectives, evaluation, and the iterative loops that make modern post-training work.

2. **[Advanced Preference Optimization](preference-optimization-advanced.md)** — Beyond DPO: IPO, KTO, ORPO, SimPO, reward model training, and the choice between RLHF, DPO-family, and RLVR.

3. **[Model Merging](model-merging.md)** — Combining capabilities from different checkpoints: weight averaging, task arithmetic, TIES/DARE, and practical merging strategies.

## Connections

- **→ [Post-Training Pipeline](post-training-pipeline.md)**: The detailed "how" of each stage.
- **→ [Advanced Preference Optimization](preference-optimization-advanced.md)**: The alignment techniques that make models helpful and safe.
- **→ [Model Merging](model-merging.md)**: Combining post-trained models without retraining.
- **→ [Reasoning RL](../reasoning/reasoning-rl.md)**: The RLVR stage draws from reasoning RL techniques.
- **→ [Synthetic Data](../synthetic-data/index.md)**: Post-training relies heavily on synthetic instruction and preference data.
- **→ [RLHF & Alignment](preference-optimization-advanced.md)**: The preference optimization stage is the core of alignment.

## Knowledge Check

<div class="quiz" data-questions='[{"question": "Why must SFT (Supervised Fine-Tuning) come before preference optimization in the post-training pipeline?", "options": ["SFT is faster to train", "The model must follow instructions before it can be aligned - you can&#39;t meaningfully compare chosen vs rejected responses if the model can&#39;t produce coherent responses", "Preference optimization requires more data", "SFT is cheaper than preference optimization"], "correct": 1, "explanation": "The model must follow instructions before it can be aligned. SFT teaches the model the format and how to respond to requests. Only after the model can reliably produce instruction-following responses can you meaningfully compare \"chosen\" (high-quality) vs \"rejected\" (low-quality) pairs in preference optimization. Attempting preference optimization before SFT would be like trying to teach style to someone who hasn&#39;t learned grammar."}, {"question": "Where does most of the personality and capability difference between models like GPT-4 and Claude come from?", "options": ["Different pre-training data", "Different model architectures", "Post-training choices - two models with the same pre-training can behave very differently after post-training", "Different tokenizers"], "correct": 2, "explanation": "Post-training is where most of the \"personality\" and \"capability\" of a modern LLM comes from. Two models with the same pre-training can behave very differently after post-training. GPT-4 and Claude have similar base capabilities but very different personalities, safety profiles, and reasoning abilities — all from post-training choices (instruction data, preference data, safety training approaches)."}, {"question": "Why is safety training typically performed last in the post-training pipeline?", "options": ["Safety training is the fastest stage", "If you train safety early, subsequent training stages might erode it - safety training at the end ensures it sticks", "Safety data is always available last", "Safety training requires the smallest dataset"], "correct": 1, "explanation": "Safety guardrails should be the final layer. If you train safety early in the pipeline, subsequent training stages (preference optimization, RLVR) might erode the safety behavior through catastrophic forgetting or distribution shift. Safety training at the end ensures it \"sticks\" as the final behavior the model exhibits. This is why companies often do iterative safety training and red-teaming as the last step before deployment."}]'></div>
