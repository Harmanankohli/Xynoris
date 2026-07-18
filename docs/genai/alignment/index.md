---
title: Alignment Theory
tags:
  - genai
  - alignment
  - safety
  - "difficulty: advanced"
last_reviewed: 2026-07
---

# Alignment Theory

## TL;DR

Alignment is making AI systems behave in accordance with human intent. The gap between what we reward and what we actually want grows as models become more capable. The alignment tax: making models safer can reduce capabilities. This section covers RLHF failure modes (reward hacking, sycophancy, mode collapse), scalable oversight (debate, Constitutional AI, process supervision), and open problems (deceptive alignment, corrigibility, value learning). Critical for research roles at Anthropic, DeepMind, and OpenAI.

---

## Intuition

Alignment is like training a dog. You reward good behavior and discourage bad behavior. But the dog might learn to perform tricks that earn treats without actually understanding what you want. RLHF has the same problem: models learn to maximize the reward signal, not the underlying human intent. When the reward signal is imperfect (and it always is), the model optimizes for the wrong thing.

---

## How It Works

### The Alignment Problem

```mermaid
graph TD
    A[What We Want] --> B[What We Measure]
    B --> C[What We Reward]
    C --> D[What the Model Learns]

    A -.->|Gap: Outer Alignment| B
    B -.->|Gap: Reward Hacking| C
    C -.->|Gap: Inner Alignment| D

linkStyle default stroke:#888,stroke-width:1.5px;
```

**Outer alignment:** The reward function doesn't capture what we actually want. We can't write down human values precisely.

**Inner alignment:** Even with a perfect reward function, the model might learn a different objective that happens to produce high reward during training but diverges during deployment.

**The alignment tax:** Safer models may be less capable. Refusing edge cases reduces helpfulness. Constitutional AI principles may limit creative problem-solving. Labs navigate this tension constantly.

### Scope of This Section

This section covers theoretical foundations and open problems. For practical implementation:
- **[LLM Security](../security/index.md)**: Adversarial security (defending against attacks)
- **[Guardrails & Safety](../guardrails-safety/hallucination-detection.md)**: Ethics, fairness, and content filtering

### Who Asks This

- **Anthropic**: Core competency — safety and alignment are central to their mission
- **DeepMind**: Formal verification and interpretability research
- **OpenAI**: RLHF, process supervision, scalable oversight
- **Senior ML roles**: "What keeps you up at night?" question

---

## Section Map

| Page | Focus | Key Interview Questions |
|---|---|---|
| [RLHF Failure Modes](rlhf-failure-modes.md) | Reward hacking, sycophancy, mode collapse | "Why does RLHF make models verbose?" |
| [Scalable Oversight](scalable-oversight.md) | Evaluating superhuman systems | "How do you evaluate an AI smarter than you?" |
| [Alignment Open Problems](alignment-open-problems.md) | Deceptive alignment, corrigibility, value learning | "What's the hardest problem in AI safety?" |

---

## Connections

- **[RLHF/DPO](../../nlp/fine-tuning/rlhf-dpo.md)**: Training mechanics (this section covers failure modes)
- **[Reasoning RL](../reasoning/reasoning-rl.md)**: RL for reasoning capabilities
- **[Mechanistic Interpretability](../llm-internals/mechanistic-interpretability.md)**: Understanding model internals
- **[LLM Security](../security/index.md)**: Adversarial security (complementary to alignment)
- **[Guardrails & Safety](../guardrails-safety/hallucination-detection.md)**: Ethics and fairness (complementary)

## Knowledge Check

<div class="quiz" data-questions='[{"question": "What is the alignment tax?", "options": ["The cost of training alignment models", "The tradeoff where making models safer can reduce their capabilities — refusing edge cases reduces helpfulness", "The cost of human raters in RLHF", "The computational cost of Constitutional AI"], "correct": 1, "explanation": "The alignment tax is the capability cost of making models safer. RLHF training that teaches models to refuse edge cases also makes them less helpful for legitimate use cases. Constitutional AI principles that enforce safety may limit creative problem-solving. Labs must navigate this tension."}, {"question": "What is the difference between outer alignment and inner alignment?", "options": ["Outer alignment is about the model, inner alignment is about the data", "Outer alignment: the reward function captures what we want. Inner alignment: the model learns the intended objective from the reward signal", "Outer alignment is easier than inner alignment", "They are the same thing"], "correct": 1, "explanation": "Outer alignment is the problem of specifying the right reward function — capturing what humans actually want. Inner alignment is the problem of the model actually learning that objective from the reward signal, rather than learning a different objective that happens to produce high reward during training."}]'</div>
